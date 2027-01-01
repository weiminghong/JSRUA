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
    "graph": """Edit previousNodes or return a flat dictionary, e.g. nodes={part:{xyz:[x,y,z],site:true}}.
Each named value can be [x,y,z], a detached THREE.Object3D or a plain record
with xyz OR matrix (16 numbers, world column-major), optional parent, bounds, site.
For a relative transform use {parent:name,local:[x,y,z]} or local matrix array.
Replace the old record to switch representations. No nested trees.
Return {nodes,readout,memory,windows}. Only nodes and readout are required.""",
}
_BUILD["snapshot"] = _BUILD["program"] + """
Re-submit the build source with reconstruct after each primitive."""

_GUIDE = """
A read-only run_program costs one full program call. Query current calibration
with robo.camera_meta() as needed. Sensor queries, scene construction and
conditional control can share a call. The optional guide describes additional
tools outside this interface. Only use the listed API. Stop when evidence
is insufficient.
Use inline run(robo) for orchestration. Author a scene and its policy as two
JavaScript strings. Decide what physical change would justify continuing an
interaction. Write an observer for that change and a prediction for each
action you would actually consider. Use the next observation to check your
prediction before relying on it again. A routine positioning move may have
no informative visual consequence and can use a plain geometric intent.
s=robo.scene. s.reconstruct(source, windows, policy, memory=None, check_camera=None) installs
them. No imports or files. THREE is available. Use current RGB, metric depth,
camera_meta, state or show. No world maps. Use s.perform for motion. Coordinates
are world metres, pixels [row,col], EEF quaternions wxyz, THREE quaternions xyzw.

windows maps a short name to [camera,row,col,height,width], up to eight crops
totalling at most 8192 pixels across all height*width products. Use head, left_wrist or right_wrist.
In source define observe(crops) and build(frame,memory,previousNodes).
observe runs in its own fresh JS context on only the current named crops.
Return a flat dictionary of 1-6 numeric visual measurements of the manipulated
object's motion or observable interaction with its surroundings. Choose the
measurements yourself. Keep their meanings stable and use null for unknowns.
Write how to recover the facts your control depends on from each new image.
Use them in build or propose when they affect a target or its validity.
Returning measurements in readout alone does not update any node.
Choose cues that could distinguish the consequences of your alternatives,
including an observable interaction when motion alone is uninformative.
Keep genuine no-change predictions. Do not encode a preference in a sensor.
No arm state, commanded pose, desired goal, stage or memory in observe.
For visually located targets, return {effects,anchors} from observe. Bind
up to four named nodes to current image measurements. Each anchors[name] is
{view,rc:[row,col],band,radius_m} or null when lost. Use the crop key and
local integer pixel, depth tolerance band in metres and maximum association
distance radius_m from your proposed node origin. A point uses local median
depth. Add normal:[nx,ny,nz] (unit world normal) ONLY for the center of a
visible planar patch. This runs surfaceFrame at three tolerances. Keep a
stable name in build even if lost. frame.anchors[name].xyz is measured or
null. The host updates that node and its descendants before propose. Missing,
ambiguous or distant matches block dependent commands. Inspect state.tracking
for anchors, blocked names and proposed positions before correction.
Keep offsets local to preserve this correction. Do not bind imagined points.
For pixel coordinates include pixels and clipped alongside effects.
pixels maps each image coordinate key to [cropName,"row" or "col"], global
image coordinates. clipped lists unreliable effect keys. trackPixels(crop,
accept) calls accept(rgb,depth,localRow,localCol) and returns global row,col,
count,clipped. projectSite(crop,xyz) returns local row,col,depth,inside or null.
build receives the result as frame.effects. Name relevant components uniquely
with stable identifiers. %s
readout maps short names to numbers or null (unknown). Initialize memory in
build. It is null on a fresh start unless you pass a seed to reconstruct.
An explicit {} is initialized. Return a small object for the next frame
or null to clear it. Same-frame edits reuse the original input.
Optional windows apply to the next frame. frame has step, arms, action and crops.
frame.previousReview is null or {step,views} from the previous completed motion's
pre-action check. It is historical evidence, not a measurement at the new step.
Each crop has rgb[row][col][channel], depth[row][col] (null if invalid), rc, K, E. unproject(crop,row,col)
returns a world Vector3 or null at a local pixel. Components are hypotheses.
For one matched landmark, fitSite([[crop,row,col],...]) fits 2-3 distinct views
and returns {point,error_px,gap_m,determinant} or null for degenerate rays.
Verify correspondences and check reprojection errors before using a fit.
surfaceFrame(crop,row,col,normal,band) measures a connected planar patch at
a local seed pixel. Supply a world normal [x,y,z] and optical depth tolerance
in metres. Returns {center,shortAxis,longAxis,spans,count,clipped} or null.
The first three are world xyz arrays. Spans are visible widths in metres.
Axes can flip or swap. Occlusion can shrink the patch. Choose which evidence
and local frames matter for your proposals and check them after motion.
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

Define propose(h,alternatives) in policy. h.measurements has up to four readouts.
h.measurements.at(-1) is the latest. h.records has aligned {idx,action,state}.
h.records.at(-1).state has arms.left and arms.right (eef_pos, tcp_pos,
eef_quat, gripper), effects, nodes, evidence and forecast_error.
Each named node has parent, matrix (world column-major), bounds
(local min/max or null), site. Author local frames and relations yourself.
Each intent must name a CURRENT node:
{action:"move_to",arm,node,offset,substeps}, optional quat, limit_m (EEF
translation cap) and tip ("tcp" default or "eef"). Optional
approach:{axis:[x,y,z],tolerance_m} defines a local approach line. Outside
the tolerance the motion only aligns perpendicular to the axis. Recheck the
observation before pursuing the goal again. offset is local xyz relative
to the node, default zero. Never pass world xyz or duplicate world targets.
Specify the desired geometric goal. The resolver uses recent measured EEF
misses for bounded translation correction. Inspect d["nominal"] for the
original target and d["candidates"][d["selected"]] for the command. A reached
command does not establish contact or accuracy at the intended site.
solveLocal(initialOffset,radius,cost) minimizes your finite cost(offset) in
a local box and returns {offset,value}. Check residuals before proceeding.
Other intents: {action:"set_gripper" or "release",arm,node,val,steps} or
{action:"rotate_wrist",arm,node,delta_yaw_deg,substeps}. Counts 1-50.
Defaults are 25 substeps, 10 gripper steps and val=1 for release only.
Omit requires or pass [] to require ALL effects. A nonempty requires list
selects effect keys. Missing or clipped required
measurements block motion. Optional within_m bounds TCP distance to node,
tolerance_m requires an observed site depth residual within that tolerance.
For a new crop return {look:windows}. On reobserved, propose again at the same
step. One reframe per step. Return [] for review without motion.
To act only for expected progress, return {compare:[intent,...]} for 1-4
distinct choices. Define predict and value. The best outcome must strictly
beat the current measurements scored by the same value or you receive
no_predicted_gain without motion. Inspect the evidence and revise or pause.
If unchanged measurements can also be useful, return a plain intent or an
array of 2-4 choices ranked against each other. A plain single intent needs
no score and can still make a testable prediction. Never invent alternatives.
h.effects is the aligned history of observe outputs. predict(h,a) sees the
resolved native command (move_to has world EEF xyz) and returns
predicted NEXT visual measurements for the same nonempty subset of observe
keys for every candidate. These are checked after execution by observe.
Do not copy commands into predictions. value(h,p) scores only the supplied
measurements given the current history. Higher finite utility wins. No tie breaker.
build sees frame.last_transition before updating the scene. The policy sees
the same h.records.at(-1).state.last_transition (null initially, otherwise
{step,action,before,predicted,observed,error,change,movement,alternatives}).
alternatives lists {predicted,error} in the PREVIOUS build's alternative order,
all for the actual command. error = observed minus predicted. change = observed
minus before. Unknown residuals are null. A same-step reframe preserves this
first comparison. Use your own evidence to retain, revise or reject hypotheses.
movement contains arm,
delta_m (actual EEF displacement) and remaining_m (target minus actual EEF,
null for gripper). Use measured changes and errors
to update your proposals and estimates. Distinguish missing evidence from zero.
state.interrupted holds any immediately preceding incomplete attempt with
action, executed count, movement and optional visual observation at the stop.
Keep this separate from completed predictions. Check the step before use.
The stages run independently. No shared globals across calls.
Inspect s.components(). Use d=s.propose(). Before s.perform(d["ticket"]),
check the choice and optional d.get("observation_effect"). When compared,
the same code ran with previous crops and current robot state. changed_effects
lists measurements that differed. command_fields lists changed command fields
([] means identical, null means the prior view gave no command). Check whether
your decision should depend on these measurements. Keep a valid static target.
Revise or pause if the basis for acting is lost. Unresolved ties, command_echo, missing evidence and
unresolved disagreement produce no ticket. Inspect d["abstain"] and s.components().
One ticket permits one primitive. Inspect the receipt and scene status before
continuing. Only scene status "ready" permits another proposal. It describes
the current observation, never motion success. If a full path missed its
target and the new scene is ready, inspect s.components()["interrupted"]
and the measured pose before deciding again. A zero-step plan_failed may
also leave status ready after unchanged inputs are verified. Check interrupted
and propose a different action or stop. Repeating that pose is blocked.
Other stops end the program.
After two consecutive identical completed move_to commands a third identical
request in one run returns repeated_move without a ticket. Inspect feedback.
End the episode with one finish tool call. Supply both status (success,
failure or stuck) and a short summary string, including after a program error.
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
