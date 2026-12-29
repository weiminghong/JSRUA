"""Shared RoboTwin inline contract for both sides of the comparison."""
from hashlib import sha256
from pathlib import Path


GUIDE_SHA256 = "08c419b0494bd27e050496da4a0a40918e292ae3140cf539658632f39937b439"
INLINE = (
    "Supply only inline Python code defining run(robo). Each call gets a fresh "
    "namespace with np and math. Files, persistent helpers, network access and "
    "shell commands are unavailable. Use robo.guide() for the optional RPent "
    "operating guide as text. It takes no arguments."
)


def read_guide(workspace):
    """Pin the bytes before disclosure. No caller-controlled paths."""
    root = Path(workspace)
    path = root / "guides" / "GUIDE_RPENT.md"
    if root.is_symlink() or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked operating guide")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != GUIDE_SHA256:
        raise ValueError("unexpected operating guide")
    return raw.decode("utf-8")


def inline_prompt(native, *, max_programs=None):
    """Replace only the pinned upstream Program instructions, before the API."""
    head, sep, rest = native.partition("# API reference (the `robo` object)")
    start = "# How the episode is scored"
    stop = "Programs run in a sandbox:"
    if (not sep or head.count(start) != 1 or head.count(stop) != 1
            or "Reference guides:" not in head or "`run_program`" not in head
            or head.index(start) >= head.index(stop)):
        raise ValueError("unrecognized Program prompt")
    scoring = head[head.index(start):head.index(stop)].strip()
    budget = head[:head.index(start)].rstrip().split("\n")[-1]
    if max_programs is None:
        expected = "You may call it as many times as the budget allows."
    elif max_programs == 1:
        expected = "You may call it EXACTLY ONCE:"
    else:
        expected = f"You may call it at most {max_programs} times;"
    if not budget.startswith(expected):
        raise ValueError("unexpected Program budget")
    return (
        "# How you control the robot\n\n"
        "Control the dual-arm RoboTwin robot with `run_program`. " + INLINE +
        " No language model runs inside the program. Use the returned stdout, "
        "status, primitive calls and robot state to decide what to do next. "
        "Motion feedback includes head and both wrist views. " + budget +
        "\n\n" + scoring + "\n\n" + sep + rest
    )


def operating_notes(text):
    """Keep upstream operating advice, removing bullets tied to excluded APIs."""
    import re
    blocks = re.split(r"(?m)(?=^- |^## )", text)
    excluded = ("world_map(", "sample_world_xyz(", "query_world_map(", "`render()`")
    return "".join(block for block in blocks if not any(x in block for x in excluded))
