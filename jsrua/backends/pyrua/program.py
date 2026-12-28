"""Explicit JSON capabilities. No model-selected host attributes or file paths."""
from dataclasses import fields, is_dataclass
from functools import partial
import math

from jsrua.runtime.program import execute
from .contract import INLINE, read_guide


ROBOT = ("state world_map depth image show sample_world_xyz move_to rotate_wrist "
         "set_gripper release camera_meta query_world_map").split()
SCENE = ("add discard check where surface reanchor lateral advance evidence align "
         "preview_alignment point relation state checkpoint progress contact_view "
         "cancel_contact world observe bind rebind decide recover options execute "
         "stage plan carry_state place_on prepare pick approach route move close "
         "program components propose perform").split()
BUILDER = ("object", "part", "use", "relate", "prepare")


def data(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): data(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (tuple, list)):
        return [data(v) for v in value]
    if is_dataclass(value):
        return data({f.name: getattr(value, f.name) for f in fields(value)})
    if type(value).__module__.startswith("numpy"):
        return data(value.tolist())
    if type(value).__module__.startswith("PIL."):
        import numpy as np
        return np.asarray(value).tolist()
    raise TypeError("unsupported result")


def invoke(fn, /, *args, **kwargs):
    return data(fn(*args, **kwargs))


def camera_call(fn, /, *args, **kwargs):
    for camera in (*args[:1], kwargs.get("camera", "head"), kwargs.get("view", "head")):
        if camera not in ("head", "left_wrist", "right_wrist"):
            raise ValueError("camera")
    if kwargs.get("resolution", "high") not in ("low", "high"):
        raise ValueError("resolution")
    return invoke(fn, *args, **kwargs)


def capabilities(robo):
    callbacks = {}
    for prefix, obj, methods in (("robot.", robo, ROBOT),
                                 ("scene.", getattr(robo, "scene", None), SCENE)):
        for name in methods:
            fn = getattr(obj, name, None)
            if callable(fn):
                check = camera_call if prefix == "robot." and name in {
                    "image", "depth", "world_map", "show", "camera_meta",
                    "sample_world_xyz", "query_world_map"} else invoke
                callbacks[prefix + name] = partial(check, fn)
    if "scene.program" in callbacks:
        builders = {}

        def start():
            if len(builders) >= 16:
                raise ValueError("builder budget")
            key = len(builders)
            builders[key] = robo.scene.program()
            return key

        def build(name, key, /, *args, **kwargs):
            return invoke(getattr(builders[key], name), *args, **kwargs)

        def compile_scene(key):
            return data(robo.scene.compile(builders.pop(key)))

        callbacks["scene.program"] = start
        callbacks["scene.compile"] = compile_scene
        for name in BUILDER:
            callbacks["builder." + name] = partial(build, name)
    return callbacks


def isolated(original):
    """Wrap the native Program class *before* installing the scene toolkit."""
    class Isolated(original):
        def get_tools_spec(self):
            tools = super().get_tools_spec()
            program, = [tool for tool in tools if tool["name"] == "run_program"]
            program["description"] = INLINE
            program["input_schema"] = {
                "type": "object", "required": ["code"], "additionalProperties": False,
                "properties": {"code": {"type": "string", "minLength": 1}},
            }
            return tools

        def _run_program(self, args):
            from pyrualean.arms import ArmResult
            from pyrualean.sandbox import audit_source, blocked_names
            self._program_evidence = {}
            if self.arm != "program" or set(args) != {"code"} or type(args["code"]) is not str:
                return ArmResult({"error": "inline Program required"})
            if not self._budget_left(self._program_index) or (
                    self.max_programs is not None and self._program_index >= self.max_programs):
                return ArmResult({"error": "program budget exhausted"})
            self._program_index += 1
            before = self._snapshot()
            extra = {"program": self._program_index}
            try:
                source = args["code"].replace("\r\n", "\n").replace("\r", "\n")
                self._program_evidence["file"] = f"program_{self._program_index:02}.py"
                self._last_flags = audit_source(source, workspace=self.workspace)
                self._program_evidence["audited"] = source.encode()
                if blocked_names(source):
                    raise ValueError("denied")
                def compiled(raw):
                    if raw != self._program_evidence["audited"]:
                        raise ValueError("source changed")
                    self._program_evidence["compiled"] = raw
                callbacks = capabilities(self.robo)
                callbacks["robot.guide"] = partial(read_guide, self.workspace)
                extra["stdout"] = execute(source, callbacks,
                                          min(self.program_timeout_s or 30, 120),
                                          on_compiled=compiled)
                extra["status"] = "completed"
            except Exception:
                if "compiled" in self._program_evidence:
                    extra["status"] = "error"
                extra["exception"] = "isolated program rejected or failed"
            result = self._feedback(before, extra)
            for record in result.result.get("primitive_calls", []):
                if record.get("error"):
                    record["error"] = "request failed"
            return result
    return Isolated


class ForecastEvaluator:
    """One model source, fresh workers per stage, no motion capabilities."""

    def __init__(self, source, on_compiled):
        import ast
        from pyrualean.sandbox import blocked_names
        names = [n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
        if blocked_names(source) or any(names.count(k) != 1 for k in
                                        ("measure", "propose", "predict", "value")):
            raise ValueError("invalid policy source")
        self.source = source
        self.on_compiled = on_compiled

    def _invoke(self, stage, body, callbacks):
        source = self.source + "\n\ndef run(robo):\n" + "".join(
            "    " + line + "\n" for line in body.splitlines())
        outputs = []
        execute(source, {**callbacks, "robot.report": outputs.append},
                on_compiled=lambda raw: self.on_compiled(stage, raw))
        if len(outputs) != 1:
            raise ValueError("expected exactly one stage result")
        return outputs[0]

    def __call__(self, stage, *args):
        if stage not in ("propose", "predict", "value"):
            raise ValueError("unknown policy stage")
        return self._invoke(stage, f"robo.report({stage}(*robo.inputs()))",
                            {"robot.inputs": lambda: args})

    def measure(self, rgb, xyz, state):
        import numpy as np

        def frame(cam, kind):
            if cam not in ("head", "left_wrist", "right_wrist") or kind not in ("rgb", "xyz"):
                raise ValueError("invalid sensor")
            a = rgb[cam] if kind == "rgb" else xyz[cam]
            return np.asarray(a, dtype="u1" if kind == "rgb" else "<f4").tobytes().hex()

        body = """rgb, xyz = {}, {}
for c in ('head','left_wrist','right_wrist'):
    rgb[c] = np.frombuffer(bytes.fromhex(robo.frame(c,'rgb')),dtype='u1').reshape(240,320,3)
    xyz[c] = np.frombuffer(bytes.fromhex(robo.frame(c,'xyz')),dtype='<f4').reshape(240,320,3)
robo.report(measure(rgb,xyz,robo.inputs()))"""
        result = self._invoke("measure", body, {"robot.frame": frame, "robot.inputs": lambda: state})
        if not isinstance(result, dict) or not 1 <= len(result) <= 24:
            raise ValueError("invalid measurement count")
        return result


def dispatch_choice(robo, decision):
    """Commit the selected primitive once, from the current RoboTwin state."""
    from jsrua.planning.choice import command
    state = robo.state()
    if state.terminated or state.truncated or state.step != decision.step:
        raise ValueError("stale decision or episode ended")
    args = command(decision.action)
    primitive = {"move_to": robo.move_to, "set_gripper": robo.set_gripper}[args.pop("action")]
    return primitive(**args)
