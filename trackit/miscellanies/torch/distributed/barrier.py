"""Barriers that honour their own timeout on every rank.

torch.distributed.monitored_barrier(timeout=...) only applies the timeout on rank 0; the ranks that wait use the
send/recv timeout of the process group (set at init_process_group / new_group), so a long critical section on
rank 0 makes the waiting ranks fail after the group timeout whatever timeout the barrier was given.

torch_distributed_barrier: since torch 2.12 dist.barrier takes a per-call timeout that the gloo backend applies on
every rank, so on such torch it is a plain gloo barrier (on the auxiliary gloo group, or on the default group when
that is gloo). A timeout there is fatal for the group (fail fast, by design). Otherwise, and always for
torch_distributed_zero_first (per-node scope, failure propagation), the c10d store that init_process_group created
(a TCPStore hosted by rank 0, or by the torchrun agent) is used instead of collectives: every rank blocks in
store.wait on a key with its own deadline, and the store wakes it up the moment the key is set (no polling;
sub-millisecond release latency).

Keys: every call site (file:line) has its own counter, so matching calls on different ranks meet on the same key
while an extra or reordered call on one rank waits on a key nobody sets and times out with the key in the
message. A rank-0-only zero_first call nested inside a section (a helper that only rank 0 reaches) is therefore
harmless; a barrier reached by one rank only still times out. The keys also carry the torchrun restart count: with
--max_restarts > 0 the restarted workers connect to the same agent-hosted store, whose keys survive the restart
(torch >= 2.6 no longer prefixes the worker store per attempt), and must not meet the previous attempt's keys.

Failures: an exception (including SystemExit / KeyboardInterrupt) inside the rank-0 section is published through
the key, so the waiting ranks raise at once instead of waiting out the timeout; a barrier that timed out on one
rank is marked failed for the late ranks too. A rank that dies without publishing anything is noticed when it
hosted the store (the waiters lose the store and raise) or by the launcher (torchrun kills the whole group);
otherwise the waiters wait out their timeout. While a rank is inside store.wait, Python signal handlers (Ctrl-C)
run only once the wait returns; under torchrun that is irrelevant because the agent terminates the workers.
"""
import os
import sys
import inspect
import threading
import time
from contextlib import contextmanager
from datetime import timedelta
from typing import Optional, Callable, Dict, List, Tuple

import torch.distributed as dist

from . import is_dist_initialized, get_rank, get_world_size, get_local_rank, get_local_world_size, get_node_index, \
    get_aux_process_group

DEFAULT_TIMEOUT = timedelta(minutes=30)
_MIN_WAIT = timedelta(milliseconds=1)  # a non-positive timeout still looks at the key once
_KEY_PREFIX = 'trackit.barrier'
_ATTEMPT_ENV = 'TORCHELASTIC_RESTART_COUNT'  # set by torchrun on every worker, bumped on each restart; absent otherwise

_site_counters: Dict[Tuple[str, str], int] = {}
_site_counters_lock = threading.Lock()
# torch >= 2.12: dist.barrier(timeout=...) exists and the gloo backend honours it on every rank
_DIST_BARRIER_HAS_TIMEOUT = 'timeout' in inspect.signature(dist.barrier).parameters


def _gloo_barrier_group() -> Optional[dist.ProcessGroup]:
    """The gloo group torch_distributed_barrier runs dist.barrier(timeout=) on: the auxiliary group when there is
    one, else the default group when that is gloo. None when this torch has no per-call barrier timeout or no gloo
    group is available (NCCL only): the store protocol is used then."""
    if not _DIST_BARRIER_HAS_TIMEOUT:
        return None
    group = get_aux_process_group()
    if group is None:
        group = dist.group.WORLD
    return group if dist.get_backend(group) == 'gloo' else None


def _get_store():
    """The c10d store behind the default process group (init_process_group always creates one)."""
    from torch.distributed.distributed_c10d import _get_default_store
    return _get_default_store()


def _call_site(depth: int) -> str:
    frame = sys._getframe(depth)
    path = frame.f_code.co_filename
    return f'{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}:{frame.f_lineno}'


def _next_key(kind: str, site: str) -> str:
    with _site_counters_lock:
        number = _site_counters.get((kind, site), 0) + 1
        _site_counters[(kind, site)] = number
    return f'{_KEY_PREFIX}/attempt{os.environ.get(_ATTEMPT_ENV, "0")}/{kind}/{site}/{number}'


def _first_line(e: BaseException) -> str:
    return (str(e).splitlines() or [''])[0]


def _is_wait_timeout(e: BaseException) -> bool:
    # TCPStore / PrefixStore raise DistStoreError('wait timeout after <n>ms, keys: ...') (a RuntimeError before
    # torch 2.1) when the wait's own timeout elapses; every other failure means the store is gone
    return isinstance(e, RuntimeError) and 'wait timeout' in str(e)


def _wait_for_key(store, key: str, timeout: timedelta, waiting_for: str,
                  missing_ranks: Optional[Callable[[], List[int]]] = None):
    """Blocks until `key` exists: one store.wait with the whole timeout, so the store wakes this rank up as soon
    as the key is set. Raises RuntimeError after `timeout` or when the store is lost."""
    try:
        store.wait([key], max(timeout, _MIN_WAIT))
        return
    except Exception as e:
        if not _is_wait_timeout(e):  # the store is gone: its host process (rank 0 or the launcher) exited or crashed
            raise RuntimeError(f'distributed barrier {key}: lost the c10d store while waiting for {waiting_for} '
                               f'({type(e).__name__}: {_first_line(e)})') from e
    detail = ''
    if missing_ranks is not None:
        try:
            detail = f'; ranks that have not arrived: {missing_ranks()}'
        except Exception:
            pass
    raise RuntimeError(f'distributed barrier {key} timed out after {timeout} waiting for {waiting_for}{detail}')


def _get_status(store, key: str) -> str:
    return bytes(store.get(key)).decode('utf-8', errors='replace')


def _encode_status(status: str) -> bytes:
    # bytes, not str: the store rejects str values holding lone surrogates (file names decoded with surrogateescape
    # inside an exception message), which would replace the original exception on rank 0 and leave nothing published
    return status[:4000].encode('utf-8', errors='backslashreplace')


def _publish(store, key: str, status: str):
    if store.check([key]):
        raise RuntimeError(f'distributed barrier {key} was already published: barrier calls differ between ranks, '
                           f'or the store still holds keys of an earlier run')
    store.set(key, _encode_status(status))


def torch_distributed_zero_first(on_local_master: bool = True, timeout: Optional[timedelta] = None):
    """Context manager: rank 0 (of every node when on_local_master, else of the world) runs the block first; the
    other ranks wait for it to finish, up to `timeout` (default DEFAULT_TIMEOUT), then run the block themselves.
    When rank 0 raises inside the block, the waiting ranks raise a RuntimeError naming the failure."""
    return _zero_first(_call_site(2), on_local_master, timeout)


@contextmanager
def _zero_first(site: str, on_local_master: bool, timeout: Optional[timedelta]):
    if not is_dist_initialized():
        yield
        return
    timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
    if on_local_master:
        rank, scope, master = get_local_rank(), f'node{get_node_index()}', get_node_index() * get_local_world_size()
    else:
        rank, scope, master = get_rank(), 'world', 0
    store = _get_store()
    key = _next_key(f'zero_first/{scope}', site)
    if rank != 0:
        _wait_for_key(store, key, timeout, f'rank {master} (rank 0 of {scope}) to finish its section')
        status = _get_status(store, key)
        if status != 'ok':
            raise RuntimeError(f'rank {master} (rank 0 of {scope}) failed in its section: {status.removeprefix("error:")}')
        yield
        return
    try:
        yield
    except BaseException as e:  # SystemExit / KeyboardInterrupt included: release the waiters immediately
        try:
            _publish(store, key, f'error:{type(e).__name__}: {e}')
        except Exception as publish_error:  # e.g. the store is gone: e stays the exception raised here
            print(f'distributed barrier {key}: could not publish the failure to the waiting ranks '
                  f'({type(publish_error).__name__}: {_first_line(publish_error)})', file=sys.stderr)
        raise
    else:
        _publish(store, key, 'ok')


def torch_distributed_barrier(timeout: Optional[timedelta] = None):
    """All ranks wait for each other, up to `timeout` (default DEFAULT_TIMEOUT) on every rank. On torch >= 2.12 this
    is the gloo dist.barrier with that timeout (a timeout breaks the gloo group: the job is over). On older torch
    the store protocol is used; there a timeout on one rank marks the barrier failed, so the late ranks raise too
    instead of continuing alone."""
    if not is_dist_initialized():
        return
    timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
    site = _call_site(2)
    group = _gloo_barrier_group()
    if group is not None:
        started = time.monotonic()
        try:
            dist.barrier(group=group, timeout=timeout)
        except Exception as e:
            raise RuntimeError(f'distributed barrier at {site} failed after {time.monotonic() - started:.1f} s '
                               f'(timeout {timeout}): {type(e).__name__}: {_first_line(e)}') from e
        return
    store = _get_store()
    key = _next_key('barrier', site)
    world_size = get_world_size()
    rank = get_rank()
    release = f'{key}/release'

    def missing():
        return [r for r in range(world_size) if not store.check([f'{key}/arrived/{r}'])]

    store.set(f'{key}/arrived/{rank}', '1')
    if store.add(f'{key}/count', 1) == world_size and not store.check([release]):
        store.set(release, 'ok')
    try:
        _wait_for_key(store, release, timeout, f'all {world_size} ranks', missing_ranks=missing)
    except RuntimeError as e:
        try:  # let the ranks still to arrive fail as well
            if not store.check([release]):
                store.set(release, _encode_status(f'error:rank {rank}: {_first_line(e)}'))
        except Exception:
            pass
        raise
    status = _get_status(store, release)
    if status != 'ok':
        raise RuntimeError(f'distributed barrier {key} failed on another rank: {status.removeprefix("error:")}')
