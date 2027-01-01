"""No Python callbacks, file handles or robot bindings enter the JS context."""
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys

import quickjs


HERE = Path(__file__).resolve().parent
THREE_SHA256 = "284f4cdcf395356830e2ed2972b4fbec8eb7061bd920c54488c1ca7081c91641"


def context():
    ctx = quickjs.Context()
    ctx.set_memory_limit(80 << 20)
    ctx.set_max_stack_size(512 << 10)
    ctx.set_time_limit(0.5)
    return ctx


def bootstrap():
    raw = (HERE.parents[1] / "node_modules/three/build/three.cjs").read_bytes()
    if sha256(raw).hexdigest() != THREE_SHA256:
        raise ValueError("unexpected Three.js distribution")
    extract = (HERE / "extract.js").read_text(encoding="utf-8")
    return context().compile("globalThis.THREE={};(function(exports){" +
                             raw.decode("utf-8") + "\n})(THREE);\n" + extract)


class Engine:
    """Worker internal. Only trusted, locally compiled bytecode is deserialized."""
    def __init__(self, library, source, kind):
        names = ("propose,predict:typeof predict==='function'?predict:()=>null,"
                 "value:typeof value==='function'?value:()=>null"
                 if kind == "policy" else "build,observe:typeof observe==='function'?observe:()=>null")
        self.library = library
        self.kind = kind
        self.code = context().compile(
            'globalThis.policy=(()=>{"use strict";\n' + source + '\nreturn {' + names + '}})()')
        self.digest = sha256(source.encode()).hexdigest()

    def __call__(self, name, *args):
        if self.kind == "policy":
            if name not in ("propose", "predict", "value"):
                raise ValueError("stage")
            expr = "policy." + name + "(...input)"
        elif name == "measure":
            # Run the pinned sensor implementation without loading author code.
            expr = "measureAnchors(...input)"
        elif name == "observe":
            expr = "policy.observe(input[0])"
        else:
            if name != "build":
                raise ValueError("stage")
            expr = "extract(policy.build(...input)," + str(self.kind == "graph").lower() + ")"
        # Global mutations and candidate-dependent caches die between stages.
        ctx = context()
        ctx.eval_bytecode(self.library)
        if name != "measure":
            ctx.eval_bytecode(self.code)
        ctx.set("input", ctx.parse_json(json.dumps(args, allow_nan=False)))
        raw = ctx.eval("JSON.stringify(" + expr + """, (key,x) => {
            if (typeof x === 'number' && !Number.isFinite(x)) throw Error('nonfinite')
            return x
        })""")
        if not isinstance(raw, str) or len(raw.encode()) > 65536:
            raise ValueError("invalid result size")
        return json.loads(raw)


def stage_reply(vm, name, args):
    """Do not forward exception text, property names or stacks from a script."""
    try:
        return [name, vm(name, *args)]
    except quickjs.JSException as exc:
        line = str(exc).partition("\n")[0]
        code = {
            "Error: nonfinite": "number",
            "Error: invalid xyz": "xyz",
            "Error: expected xyz or matrix": "transform",
        }.get(line, "script")
        if line.startswith("TypeError: cannot read property"):
            code = "property"
        return ["rejected", code]


def main():
    library = bootstrap()
    run_path(str(HERE / "limits.py"))["restrict"]()
    source, kind = json.loads(sys.stdin.readline())
    vm = Engine(library, source, kind)
    print(json.dumps(["compiled", vm.digest, kind]), flush=True)
    for line in sys.stdin:
        name, args = json.loads(line)
        reply = stage_reply(vm, name, args)
        print(json.dumps(reply, allow_nan=False), flush=True)
        if reply[0] == "rejected":
            return


if __name__ == "__main__":
    main()
