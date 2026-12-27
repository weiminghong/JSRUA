"""Trusted side. Only the explicit per-episode callbacks cross the boundary."""
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time


def dispatch(callbacks, packet):
    if type(packet) is not list or len(packet) != 3:
        raise ValueError("bad request")
    method, args, kwargs = packet
    if (type(method) is not str or method not in callbacks or
            type(args) is not list or type(kwargs) is not dict or
            any(k.startswith("_") for k in kwargs)):
        raise ValueError("denied")
    return callbacks[method](*args, **kwargs)


def transfer(proc, message, deadline):
    data = memoryview((json.dumps(message, allow_nan=False) + "\n").encode())
    if len(data) > 64 << 20:
        raise ValueError("response too large")
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        rd, wr, _ = select.select([proc.stdout], [proc.stdin] if data else [], [], remaining)
        if wr:
            data = data[os.write(proc.stdin.fileno(), data[:4096]):]
        if rd:
            part = os.read(proc.stdout.fileno(), 65536)
            if data or not part or len(buf) + len(part) > 1 << 20:
                raise ValueError("invalid worker stream")
            buf.extend(part)
            if b"\n" in part:
                return json.loads(buf)


def execute(source, callbacks, timeout=30, *, on_compiled=None):
    """Never fall back to host execution. No repository or episode paths in RPC."""
    if sys.platform != "linux":
        raise RuntimeError("Linux isolation required")
    if type(source) is not str or not source or len(source.encode()) > 128 * 1024:
        raise ValueError("expected bounded inline program")
    env = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    worker = Path(__file__).with_name("worker.py").resolve()
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory() as scratch, subprocess.Popen(
        [sys.executable, "-I", "-B", str(worker)], cwd=scratch, env=env,
        close_fds=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, bufsize=0,
    ) as proc:
        try:
            raw = source.encode("utf-8")
            receipt = transfer(proc, source, deadline)
            if receipt != ["compiled", hashlib.sha256(raw).hexdigest()]:
                raise RuntimeError("missing or mismatched compilation receipt")
            if on_compiled is not None:
                on_compiled(raw)
            message = "run"
            for _ in range(513):
                packet = transfer(proc, message, deadline)
                if type(packet) is list and len(packet) == 2:
                    if packet[0] == "done" and type(packet[1]) is str:
                        return packet[1][:8000]
                    raise RuntimeError("isolated program failed")
                # Never disclose host exceptions, paths or tracebacks.
                try:
                    result = dispatch(callbacks, packet)
                except Exception:
                    message = {"ok": False}
                else:
                    message = {"ok": True, "value": result}
            raise RuntimeError("request budget")
        finally:
            if proc.poll() is None:
                proc.kill()
