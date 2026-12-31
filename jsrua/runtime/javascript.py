"""One bounded transaction for a build or an entire choice, with no host fallback."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .program import transfer


class StageRejected(ValueError):
    """A bounded diagnostic for a failed JS call, never a worker traceback."""

    _checks = {
        "number": "nonfinite output, check numeric inputs and operations",
        "xyz": "xyz must be a finite three-number array",
        "transform": "use exactly one of xyz or matrix and only documented node fields",
        "property": "property access failed, check the input structure",
        "script": "script evaluation failed",
    }

    def __init__(self, name, code):
        if name not in ("observe", "build", "propose", "predict", "value") or type(code) is not str:
            raise ValueError("invalid stage diagnostic")
        super().__init__(name + " - " + self._checks.get(code, self._checks["script"]))


@contextmanager
def javascript(source, kind):
    if sys.platform != "linux":
        raise RuntimeError("Linux isolation required")
    worker = Path(__file__).with_name("js_worker.py").resolve()
    deadline = time.monotonic() + 5
    with tempfile.TemporaryDirectory() as scratch, subprocess.Popen(
        [sys.executable, "-I", "-B", str(worker)], cwd=scratch,
        env={"CUDA_VISIBLE_DEVICES": ""}, close_fds=True, bufsize=0,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            receipt = transfer(proc, [source, kind], deadline)
            if receipt != ["compiled", sha256(source.encode()).hexdigest(), kind]:
                raise RuntimeError("invalid JS compilation receipt")

            def call(name, *args):
                stage, result = transfer(proc, [name, args], deadline)
                if stage == "rejected":
                    raise StageRejected(name, result)
                if stage != name:
                    raise RuntimeError("unexpected stage")
                return result

            yield call
        finally:
            if proc.poll() is None:
                proc.kill()
