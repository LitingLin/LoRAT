import sys
from typing import Optional
import os
import zmq
from zmq import Context
import multiprocessing
import pickle
import hashlib
import hmac
import signal
import time
import traceback
import psutil


def get_listening_ports(with_process_name: bool = True):
    # Get a list of all active connections
    connections = psutil.net_connections(kind='inet')

    listening_ports = []

    for conn in connections:
        # Check if the connection status is 'LISTEN'
        if conn.status == psutil.CONN_LISTEN:
            if with_process_name:
                try:
                    # Fetch the process name using the PID
                    process = psutil.Process(conn.pid)
                    process_name = process.name()
                except psutil.NoSuchProcess:
                    process_name = "Unknown"
                listening_ports.append((process_name, conn.pid, conn.laddr))
            else:
                listening_ports.append((conn.pid, conn.laddr))

    return listening_ports


def print_all_listening_ports(with_process_name: bool = True):
    listening_ports = get_listening_ports(with_process_name)

    if with_process_name:
        string = "Process Name\tPID\tAddress\t\tPort"
        string += "\n-----------------------------------------"
    else:
        string = "PID\tAddress\t\tPort"
        string += "\n-----------------------"

    for record in listening_ports:
        if with_process_name:
            process_name, pid, laddr = record
            string += f"\n{process_name}\t{pid}\t{laddr.ip}\t\t{laddr.port}"
        else:
            pid, laddr = record
            string += f"\n{pid}\t{laddr.ip}\t\t{laddr.port}"
    print(string, flush=True)


class CallbackFactory:
    def __init__(self, callback_class, args=()):
        self.callback_class = callback_class
        self.args = args

    def __call__(self):
        return self.callback_class(*self.args)


class Response:
    def __init__(self):
        self.status_code = 200
        self.body = ''

    def set_status_code(self, code):
        self.status_code = code

    def set_body(self, body):
        self.body = body


# how long a closed socket keeps trying to deliver its messages; with ZeroMQ's default (-1: forever), terminating
# the context blocked for good when the other side was gone
_LINGER_MS = 1000


def _digest(key: bytes, payload: bytes) -> bytes:
    return hmac.new(key, payload, hashlib.sha256).digest()


def _pack(key: bytes, obj) -> list:
    # a message has two frames: the HMAC-SHA256 of the pickled object under the key, then the pickled object
    payload = pickle.dumps(obj)
    return [_digest(key, payload), payload]


def _is_authentic(key: bytes, frames: list) -> bool:
    # checked before a message is unpickled: unpickling runs whatever code the pickle names
    return len(frames) == 2 and hmac.compare_digest(_digest(key, frames[1]), frames[0])


def _event_loop(socket_address, key, callback, parent_pid: Optional[int]):
    interrupt = False
    if sys.platform == 'win32':
        from zmq.utils.win32 import allow_interrupt

        def _interrupt_handler():
            nonlocal interrupt
            interrupt = True

        interrupt_context = allow_interrupt(_interrupt_handler)
    else:
        from contextlib import nullcontext
        interrupt_context = nullcontext()
    default_timeout_ms = 1000
    ctx = Context()
    with ctx, interrupt_context:
        socket = ctx.socket(zmq.REP)
        if parent_pid is not None:
            socket.setsockopt(zmq.RCVTIMEO, default_timeout_ms)
        with socket:
            try:
                socket.bind(socket_address)
            except zmq.error.ZMQError as e:
                print(f'Failed to bind socket address {socket_address}. Error: {e}')
                print_all_listening_ports()
                raise e

            while True:
                try:
                    frames = socket.recv_multipart()
                except zmq.error.Again:
                    if parent_pid is not None:
                        if not psutil.pid_exists(parent_pid):
                            break
                    if interrupt:
                        break
                    continue
                # a REP socket answers each request before it can receive the next: every path below answers or
                # ends the loop
                if not _is_authentic(key, frames):
                    socket.send_multipart(_pack(key, (403,)))
                    continue
                try:
                    command = pickle.loads(frames[1])
                except Exception as e:
                    print(f'Failed to unpickle command. Error: {e}')
                    socket.send_multipart(_pack(key, (400,)))
                    continue

                try:
                    if command == 'hello':
                        reply = _pack(key, (200,))
                    elif command == 'shutdown':
                        break
                    else:
                        response = Response()
                        callback(command, response)
                        reply = _pack(key, (response.status_code, response.body))
                except Exception as e:
                    traceback.print_exc()
                    reply = _pack(key, (500, f'{type(e).__name__}: {e}'))
                socket.send_multipart(reply)


def _server_entry(socket_address: str, key: bytes, callback, parent_pid: Optional[int] = None):
    if sys.platform != 'win32':
        # a Ctrl-C in the terminal reaches this process too (same process group); it keeps serving until the main
        # process, handling that Ctrl-C, asks it to stop (or exits: see parent_pid)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    if isinstance(callback, CallbackFactory):
        callback = callback()

    _event_loop(socket_address, key, callback, parent_pid)


class ServerLauncher:
    def __init__(self, socket_address: str, key: bytes, callback):
        self.socket_address = socket_address
        self.key = key
        self.callback = callback
        self.process = None
        self.stopped = None

    @staticmethod
    def try_bind_address(socket_address):
        try:
            ctx = Context()
            with ctx:
                socket = ctx.socket(zmq.REP)
                with socket:
                    socket.bind(socket_address)
            return True
        except Exception:
            return False

    def __del__(self):
        self.stop()

    def is_launched(self):
        return self.stopped is False

    def launch(self, wait_for_ready=True, ready_timeout=300):
        assert self.stopped is not False
        self.process = multiprocessing.Process(target=_server_entry, args=(self.socket_address, self.key, self.callback, os.getpid()))
        self.process.start()
        if wait_for_ready:
            try:
                self._wait_for_ready(ready_timeout)
            except BaseException:
                if self.process.exitcode is None:
                    self.process.kill()
                self.process.join()
                self.process.close()
                self.process = None
                raise
        self.stopped = False

    def _wait_for_ready(self, timeout):
        ctx = Context()
        with ctx:
            socket = ctx.socket(zmq.REQ)
            socket.setsockopt(zmq.LINGER, _LINGER_MS)
            with socket:
                socket.connect(self.socket_address)
                socket.send_multipart(_pack(self.key, 'hello'))
                deadline = time.monotonic() + timeout
                while not socket.poll(100):  # meanwhile, the server process may have exited (address in use)
                    if self.process.exitcode is not None:
                        raise RuntimeError(f'Server process exited with code {self.process.exitcode} before '
                                           f'answering at {self.socket_address}')
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'Server process did not answer at {self.socket_address} within '
                                           f'{timeout} s')
                frames = socket.recv_multipart()
        recv = pickle.loads(frames[1]) if _is_authentic(self.key, frames) else None
        if not isinstance(recv, tuple) or recv[0] != 200:
            raise Exception('Unexpected value')

    def stop(self, wait_for_stop=True, waiting_timeout=5):
        if self.stopped is False:
            try:
                ctx = Context()
                with ctx:
                    socket = ctx.socket(zmq.REQ)
                    socket.setsockopt(zmq.LINGER, _LINGER_MS)
                    with socket:
                        socket.connect(self.socket_address)
                        socket.send_multipart(_pack(self.key, 'shutdown'))
                if wait_for_stop:
                    self.process.join(waiting_timeout)
                    if self.process.exitcode is None:
                        self.process.kill()
                        print('Timeout when waiting for server process to exit. Killed.')
                        self.process.join()
                    self.process.close()
                    del self.process
            finally:
                self.stopped = True


class Client:
    def __init__(self, socket_address: str, key: bytes):
        self.socket_address = socket_address
        self.key = key

    def _initialize(self):
        if not hasattr(self, 'socket'):
            self.ctx = zmq.Context()
            self.socket = self.ctx.socket(zmq.REQ)
            self.socket.setsockopt(zmq.LINGER, _LINGER_MS)
            self.socket.connect(self.socket_address)

    def start(self):
        self._initialize()

    def stop(self):
        if hasattr(self, 'socket'):
            try:
                self.socket.close()
            finally:
                self.ctx.term()
            del self.socket
            del self.ctx

    def __call__(self, *args):
        self._initialize()
        self.socket.send_multipart(_pack(self.key, args))
        frames = self.socket.recv_multipart()
        if not _is_authentic(self.key, frames):
            raise RuntimeError(f'response from {self.socket_address} failed authentication (a server with another key)')
        response = pickle.loads(frames[1])
        if not isinstance(response, tuple):
            raise RuntimeError('unexpected response')
        if response[0] < 200 or response[0] >= 300:
            raise RuntimeError(f'remote procedure failed with code {response[0]}'
                               + (f': {response[1]}' if len(response) > 1 else ''))
        else:
            return response[1]
