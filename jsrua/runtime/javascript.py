"""One bounded transaction for a build or an entire choice, with no host fallback."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .program import transfer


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
                if stage != name:
                    raise RuntimeError("unexpected stage")
                return result

            yield call
        finally:
            if proc.poll() is None:
                proc.kill()
