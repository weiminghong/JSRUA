"""Single PyRUA-Lean Program entry point. Scene code runs only in isolated JS."""
import json
from pathlib import Path

import numpy as np

from jsrua.backends.pyrua.contract import inline_prompt, operating_notes
from jsrua.backends.pyrua.program import ROBOT, SENSORS, isolated
from jsrua.perception.windows import CAMERAS
from jsrua.planning.choice import ReviewRule
from jsrua.scene.live import LiveScene


_BUILD = {
    "program": """Construct a THREE.Object3D hierarchy freely. Optionally mark a visible
surface origin with object.userData.site=true for a depth comparison.
Return {root,readout,memory,windows}. Only root and readout are required.""",
    "graph": """Edit previousNodes directly or create a named dictionary of nodes.
Set node.site=true for a surface origin to compare with current depth.
Return {nodes,readout,memory,windows}. Only nodes and readout are required.""",
}
_BUILD["snapshot"] = _BUILD["program"] + """
Re-submit the build source with reconstruct after each primitive."""

_GUIDE = """
Use inline run(robo) for orchestration. Author two JavaScript strings for this
episode. s=robo.scene. s.reconstruct(source, windows, policy, memory=None, check_camera=None) installs
them. No imports or files. THREE is available. Use current RGB, metric depth,
camera_meta, state or show. No world maps. Use s.perform for motion. Coordinates
are world metres, pixels [row,col], EEF quaternions wxyz, THREE quaternions xyzw.

windows maps a short name to [camera,row,col,height,width], up to eight crops
totalling 8192 pixels. Use head, left_wrist or right_wrist. Define synchronous
build(frame,memory,previousNodes) in source. Name relevant components uniquely
with stable identifiers. %s
readout maps short names to numbers or null (unknown). Keep memory small.
Optional windows apply to the next frame. frame has step, arms, action and crops.
frame.previousReview is null or {step,views} from the previous completed motion's
pre-action check. It is historical evidence, not a measurement at the new step.
Each crop has rgb, depth (null if invalid), rc, K, E. unproject(crop,row,col)
returns a world Vector3 or null at a local pixel. Components are hypotheses.
For one matched landmark, fitSite([[crop,row,col],...]) fits 2-3 distinct views
and returns {point,error_px,gap_m,determinant} or null for degenerate rays.
Verify correspondences and check reprojection errors before using a fit.
When several interpretations remain, optionally return alternatives, a list
of up to two additional builds with the same component IDs and readout keys.
They describe the current frame and never write memory. Propose one common menu
from the primary history and alternatives [{readout,state}]. Predictions are
recomputed for each interpretation.
check_camera reserves a different view outside the crops. When a review is
available, the controller receives state.evidence["name/check"] and rescores
the same menu. residual_m is observed minus expected axial depth.
Each disagreeing pair needs a shared site geometrically consistent in one
interpretation and in measured free space in the other. A foreground surface,
mixed depth or missing pixels cannot distinguish the pair. No site proves contact.

Define propose(h,alternatives), predict(h,a), value(h,p) in policy. h.measurements is the last
up to four readouts. h.records has aligned {idx,action,state} with arms, nodes
and evidence plus forecast_error. Each named node has parent, matrix (world column-major), bounds
(local min/max or null), site. Propose 2-4 distinct alternatives of form
{action:"move_to",arm,xyz,substeps} (optional quat) or
{action:"set_gripper",arm,val,steps}, counts 1-50. Predict matching subsets
of 1-6 readout fields for each alternative. Return a finite utility, higher wins.
The stages run independently. No shared globals across calls.
Inspect s.components(). Use d=s.propose(), inspect predictions and scores,
then s.perform(d["ticket"]) only if appropriate. Ties, unknown forecasts and
unresolved disagreement produce no ticket. Inspect d["abstain"] and s.components().
One ticket permits one primitive. Inspect the receipt and scene status before
continuing. Re-propose after each motion. End the program on incomplete motion.
"""


def guide(mode):
    return "" if mode == "base" else _GUIDE % _BUILD[mode]


GUIDE = guide("program")


def episode_prompt(tool, card, images, *, budget_s, budget_mode="wall"):
    """Build one matched prompt from the actual upstream task and scoring contract."""
    from inspect import signature
    from pyrualean.play import build_prompt
    from pyrualean.prompt import api_reference, knowledge_text
    from pyrualean.robotwin import RobotwinRobot

    if (card.robot != "robotwin" or tool.arm != "program" or tool.images != "on-motion"
            or tool.robo._primitives != "no-vla"):
        raise ValueError("requires RoboTwin Program, No-VLA and on-motion images")
    native = build_prompt("program", card, budget_s=budget_s, max_programs=tool.max_programs,
                          images=tool.images, feedback=tool.feedback, guides=True,
                          budget_mode=budget_mode, primitives="no-vla")
    prompt = inline_prompt(native, max_programs=tool.max_programs)
    reference = api_reference(RobotwinRobot, primitives="no-vla")
    notes = knowledge_text("robotwin", primitives="no-vla").strip()
    tail = "\n\n".join([reference, notes, card.render()])
    if not prompt.endswith(tail):
        raise ValueError("unexpected upstream reference or task card")
    live = isinstance(getattr(tool, "_scene", None), LiveScene)
    methods = SENSORS if live else ROBOT
    api = "\n".join("robo." + name + str(signature(getattr(tool.robo, name)))
                    for name in methods)
    parts = [prompt[:-len(tail)].rstrip(), api,
             "Only these robot methods plus robo.guide() are callable. Read robot state "
             "attributes with robo.state().left or .right. Use state.terminated and "
             "state.truncated. Motion receipts are dictionaries. Operating notes describe "
             "native actuator semantics. The callable interface above takes precedence.",
             operating_notes(notes)]
    if live:
        parts.append(tool.initial_prompt(images))
    parts.append(card.render())
    return "\n\n".join(parts)


def toolkit(original, log, *, mode="program", review=ReviewRule()):
    """The host chooses the condition before the episode, never the policy."""
    if mode == "base":
        return isolated(original)
    worlds = []

    def record(row):
        with Path(log).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    class Tool(isolated(original)):
        def __init__(self, robo, *args, **kwargs):
            super().__init__(robo, *args, **kwargs)
            if worlds or self.arm != "program":
                raise RuntimeError("expected a single Program session")
            self._scene = robo.scene = LiveScene(robo, record, mode, review=review)
            worlds.append(self._scene)

        @staticmethod
        def initial_prompt(images):
            from PIL import Image
            robot = worlds[0].robot
            if set(images) != set(CAMERAS) or robot.state().step != 0:
                raise ValueError("invalid initial observation")
            shapes = {}
            for camera in CAMERAS:
                rgb = robot.image(camera, step=0)
                with Image.open(images[camera]) as image:
                    if not np.array_equal(np.asarray(image.convert("RGB")), rgb):
                        raise ValueError("card mismatch")
                shapes[camera] = list(rgb.shape[:2])
            return guide(mode) + "\nCamera shapes [rows,cols]: " + repr(shapes) + "\n"

        def _run_program(self, args):
            from pyrualean.arms import MAX_TEXT_CHARS
            self._scene.begin()
            out = super()._run_program(args)
            info = self._scene.summary()
            payload = {**out.result, "scene_update": info}
            if len(json.dumps(payload, indent=2, ensure_ascii=False)) <= MAX_TEXT_CHARS:
                out.result = payload
            record(dict(op="js_program", program=self._program_index,
                        result=out.result.get("status"), **info))
            return out

    return Tool
