"""One policy per process. Install the syscall filter before reading source."""
import contextlib
import ctypes as c
import errno
import hashlib
import io
import json
import math
import resource
import sys
from types import SimpleNamespace

import numpy as np


def restrict():
    # No path operations (including /proc), sockets, process creation, exec,
    # ptrace, signals to other processes or descriptor transfer.
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp init")
    names = ("read write close exit exit_group brk mmap munmap mremap mprotect "
             "madvise futex clock_gettime gettimeofday rt_sigaction rt_sigreturn "
             "rt_sigprocmask sigaltstack getpid gettid getrandom sched_yield")
    for name in names.split():
        num = lib.seccomp_syscall_resolve_name(name.encode())
        if num >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, num, 0):
            raise RuntimeError("seccomp rule")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (15, 16))
    limit = 1536 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if c.CDLL(None).prctl(38, 1, 0, 0, 0) or lib.seccomp_load(ctx):
        raise RuntimeError("seccomp unavailable")


def encode(v):
    if isinstance(v, (np.generic, np.ndarray)):
        return v.tolist()
    raise TypeError("expected JSON data")


def send(msg):
    print(json.dumps(msg, default=encode, allow_nan=False), file=sys.__stdout__, flush=True)


def call(method, *a, **kw):
    send([method, a, kw])
    response = json.loads(sys.stdin.readline())
    if not response["ok"]:
        raise RuntimeError("request denied")
    return response["value"]


def state(v):
    if isinstance(v, dict):
        return SimpleNamespace(**{k: state(x) for k, x in v.items()})
    return v


class Remote:
    def __init__(self, prefix, *binding):
        self.prefix = prefix
        self.binding = binding

    def __getattr__(self, name):
        def invoke(*a, **kw):
            if self.prefix == "scene." and name == "compile":
                a = a[0].binding
            value = call(self.prefix + name, *self.binding, *a, **kw)
            if self.prefix == "scene." and name == "program":
                return Remote("builder.", value)
            if self.prefix == "robot." and name == "state":
                return state(value)
            if self.prefix == "robot." and name in ("world_map", "image", "depth"):
                return np.asarray(value)
            return value
        return invoke


def main():
    restrict()
    source = json.loads(sys.stdin.readline())
    robot = Remote("robot.")
    robot.scene = Remote("scene.")
    out = io.StringIO()
    scope = {"np": np, "math": math, "scene": robot.scene}
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            raw = source.encode("utf-8")
            program = compile(source, "<episode>", "exec")
            # Policy code has not executed yet. The parent verifies this
            # receipt before authorizing any episode callback.
            send(["compiled", hashlib.sha256(raw).hexdigest()])
            if json.loads(sys.stdin.readline()) != "run":
                raise RuntimeError("missing acknowledgement")
            exec(program, scope)
            scope["run"](robot)
        send(["done", out.getvalue()[:8000]])
    except BaseException as exc:
        send(["error", type(exc).__name__[:80]])


if __name__ == "__main__":
    main()
