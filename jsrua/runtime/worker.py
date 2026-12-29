"""One policy per process. Install the syscall filter before reading source."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace

import numpy as np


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
    def __init__(self, prefix):
        self.prefix = prefix

    def __getattr__(self, name):
        def invoke(*a, **kw):
            value = call(self.prefix + name, *a, **kw)
            if self.prefix == "robot." and name == "depth":
                return np.asarray(value, dtype=np.float32)
            if self.prefix == "robot." and name == "state":
                return state(value)
            if self.prefix == "robot." and name == "image":
                return np.asarray(value, dtype=np.uint8)
            return value
        return invoke


def main():
    run_path(str(Path(__file__).with_name("limits.py")))["restrict"]()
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
