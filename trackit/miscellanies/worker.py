import queue
import threading
from typing import Callable, Optional


class SimpleWorker:
    """Runs the submitted calls one at a time, in submission order, on a daemon thread, and at close() `finalizer`
    on the same thread after them, so the finalizer (e.g. the close() of what the calls write to) never runs at the
    same time as a call. submit() blocks while max_queue_size calls wait.

    An exception in a call drops the calls queued after it and is raised once, by the next submit() or else by
    close(); a submit() after that raises RuntimeError, as does a submit() after close(). close() waits for the queued
    calls and the finalizer, then raises the exceptions not raised yet, the finalizer's chained to the call's. An
    exception during that wait (a KeyboardInterrupt, a signal handler's) leaves the worker running: close() waits
    again for the queued calls and the finalizer, then raises the recorded exceptions chained to it, or it alone. A
    second exception ends that wait, and the daemon thread goes on by itself. A second close() does nothing; a with
    block closes the worker at its end."""

    def __init__(self, finalizer: Optional[Callable[[], None]] = None, max_queue_size: int = 32):
        assert max_queue_size > 0, f'max_queue_size must be positive, got {max_queue_size}'
        self._queue = queue.SimpleQueue()  # the stop marker of close() never blocks; _free_slots bounds the calls
        self._free_slots = threading.Semaphore(max_queue_size)
        self._finalizer = finalizer
        self._closing = False
        self._failed = False  # set by the thread after a call raised: the calls queued after it are dropped
        self._call_error = None  # that call's exception until it is raised
        self._finalizer_error = None
        self._thread = threading.Thread(target=self._run, name='simple-worker', daemon=True)
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.close()

    def submit(self, func: Callable, *args):
        if self._closing:
            raise RuntimeError('submit() after close()')
        if self._failed:
            self._raise_errors()  # the call's exception, once
            raise RuntimeError('submit() after a failed call')
        self._free_slots.acquire()
        self._queue.put((func, args))

    def close(self):
        if self._closing:
            return
        self._closing = True
        try:
            self._queue.put(None)
            self._thread.join()
        except BaseException:  # interrupted: the queued calls and the finalizer still run, and close() waits again
            self._thread.join()
            raise
        finally:
            self._raise_errors()

    def _raise_errors(self):
        call_error, self._call_error = self._call_error, None
        finalizer_error, self._finalizer_error = self._finalizer_error, None
        try:
            if call_error is not None:
                raise call_error
        finally:
            if finalizer_error is not None:
                raise finalizer_error

    def _run(self):
        for func, args in iter(self._queue.get, None):
            self._free_slots.release()
            if not self._failed:
                try:
                    func(*args)
                except BaseException as e:
                    self._call_error = e  # before _failed: submit() reads _failed first
                    self._failed = True
        if self._finalizer is not None:
            try:
                self._finalizer()
            except BaseException as e:
                self._finalizer_error = e
