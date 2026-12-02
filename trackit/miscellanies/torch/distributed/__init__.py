import os
import sys
from typing import Optional
from datetime import timedelta
from contextlib import contextmanager

import torch
import torch.distributed as dist

_dist_enabled: bool = False

_rank = 0
_world_size: int = 1
_local_rank: int = 0
_local_world_size: int = 1

_group_aux: Optional[dist.ProcessGroup] = None


def is_dist_initialized() -> bool:
    return _dist_enabled


def get_world_size() -> int:
    return _world_size


def get_backend() -> Optional[dist.Backend]:
    if not is_dist_initialized():
        return None
    return dist.get_backend()


def get_aux_backend() -> Optional[dist.Backend]:
    if _group_aux is None:
        return None
    return dist.get_backend(_group_aux)


# may return None
#  None -> use main process group
def get_aux_process_group() -> Optional[dist.ProcessGroup]:
    return _group_aux


def get_local_rank() -> int:
    return _local_rank


def get_local_world_size() -> int:
    return _local_world_size


def get_node_index() -> int:
    return get_rank() // get_local_world_size()


def get_num_nodes() -> int:
    return get_world_size() // get_local_world_size()


def get_rank() -> int:
    return _rank


def is_rank_0_process() -> bool:
    return get_rank() == 0


def is_local_rank_0_process() -> bool:
    return get_local_rank() == 0


def broadcast_object_from_rank_0(obj):
    # every rank gets rank 0's object, broadcast over the auxiliary process group when there is one
    if get_world_size() == 1:
        return obj
    objects = [obj]
    dist.broadcast_object_list(objects, src=0, group=get_aux_process_group())
    return objects[0]


def _log_info(message: str, dist_backend: str, rank: int, world_size: int, local_rank: int, local_world_size: int):
    sys.stdout.write(f'| [{dist_backend}] [rank ({rank}/{world_size}) node {rank // local_world_size}.{local_rank}] {message}\n')
    sys.stdout.flush()


def _get_torchelastic_agent_store(world_size: int, timeout: timedelta) -> Optional[dist.Store]:
    # Under torchrun the agent hosts the TCPStore (TORCHELASTIC_USE_AGENT_STORE=True) and, with the static rendezvous
    # backend, keeps the same store across --max_restarts worker restarts. torch <= 2.5 namespaced each attempt's keys
    # under /worker/attempt_{TORCHELASTIC_RESTART_COUNT}; torch >= 2.6 (torch/distributed/rendezvous.py,
    # _create_c10d_store) hands the bare store to init_process_group, so a restarted attempt reads the previous
    # attempt's rendezvous keys (gloo peer addresses, NCCL unique id) and fails or hangs. Rebuild that namespace here.
    # Outside torchrun (no agent store) return None and let init_process_group do its own env:// rendezvous.
    if os.environ.get('TORCHELASTIC_USE_AGENT_STORE') != str(True):
        return None
    tcp_store = dist.TCPStore(host_name=os.environ['MASTER_ADDR'], port=int(os.environ['MASTER_PORT']),
                              world_size=world_size, is_master=False, timeout=timeout)
    return dist.PrefixStore(f"/worker/attempt_{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}", tcp_store)


def init_torch_distributed(device: str, use_aux_process_group: bool = True):
    global _dist_enabled
    global _rank
    global _world_size
    global _local_rank
    global _local_world_size
    if 'RANK' not in os.environ:
        print('Not using distributed mode')
        _dist_enabled = False
        _rank = 0
        _world_size = 1
        _local_rank = 0
        _local_world_size = 1
        return

    rank = int(os.environ["RANK"])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])

    if device == 'cuda':
        torch.cuda.set_device(local_rank)  # important
        dist_backend = 'nccl'
    else:
        dist_backend = 'gloo'

    _log_info('torch.distributed initializing', dist_backend, rank, world_size, local_rank, local_world_size)
    kwargs = {}
    if dist_backend != 'nccl':
        kwargs['timeout'] = timedelta(days=1)
    else:
        kwargs['timeout'] = timedelta(seconds=60) # reduce nccl backend timeout to 1 minutes
        pytorch_version = tuple(int(v) for v in torch.__version__.split(".")[:2])
        if pytorch_version >= (2, 3):
            kwargs['device_id'] = torch.device('cuda:{}'.format(local_rank))
    store = _get_torchelastic_agent_store(world_size, kwargs['timeout'])
    if store is not None:
        kwargs['store'] = store
    else:
        kwargs['init_method'] = 'env://'
    dist.init_process_group(backend=dist_backend, world_size=world_size, rank=rank, **kwargs)
    _log_info('torch.distributed initialized', dist_backend, rank, world_size, local_rank, local_world_size)

    # dist.barrier()

    if dist_backend == 'nccl' and use_aux_process_group:
        global _group_aux

        aux_dist_backend = 'gloo'
        _log_info('torch.distributed initializing', aux_dist_backend, rank, world_size, local_rank, local_world_size)
        _group_aux = dist.new_group(backend=aux_dist_backend, timeout=timedelta(days=1))
        assert _group_aux is not None, 'Failed to create auxiliary process group'
        _log_info('torch.distributed initialized', aux_dist_backend, rank, world_size, local_rank, local_world_size)

    _rank = rank
    _world_size = world_size
    _local_rank = local_rank
    _local_world_size = local_world_size

    _dist_enabled = True


def cleanup_torch_distributed():
    global _dist_enabled
    if _dist_enabled:
        global _group_aux
        dist.barrier()
        import gc
        gc.collect()
        if _group_aux is not None:
            dist.destroy_process_group(_group_aux)
            _group_aux = None
        dist.destroy_process_group()
        print('| torch.distributed disabled', flush=True)
        _dist_enabled = False


@contextmanager
def torch_distributed_disable_temporarily():
    global _dist_enabled

    dist_enabled = _dist_enabled
    _dist_enabled = False
    try:
        yield
    finally:
        _dist_enabled = dist_enabled
