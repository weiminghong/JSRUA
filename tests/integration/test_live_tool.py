"""Real PyRUA toolkit and robot API, synthetic image and actuator backend."""
from contextlib import ExitStack
from copy import deepcopy
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from jsrua.agent.session import episode_prompt, toolkit
from jsrua.runtime.program import dispatch
from jsrua.runtime.receipts import audit_scene_actions
from tests.unit.test_live import BUILD, GRAPH, POLICY, WINDOWS, Robot, fixture_engine


class Backend:
    def __init__(self):
        self.sensor = Robot()
        self.miss_first = False
        self.reject_first = False
        self.poses = {side: [0,0,.8,1,0,0,0] for side in ("left", "right")}

    def env_steps(self):
        return self.sensor.used

    def solved(self):
        return False

    def artifact(self, name, step=-1):
        robot = self.sensor
        assert step in (-1, robot.step)
        if name.endswith("_camera_meta.json"):
            return json.dumps(robot.camera_meta("head", step=robot.step)).encode()
        raw = io.BytesIO()
        if name.endswith("_rgb.png"):
            Image.fromarray(robot.image("head", step=robot.step)).save(raw, "PNG")
        elif name.endswith("_depth.npy"):
            np.save(raw, robot.depth("head", step=robot.step))
        else:
            raise AssertionError("unexpected artifact")
        return raw.getvalue()

    def execute_tool(self, name, args):
        robot = self.sensor
        payload = {}
        if name == "move_to":
            if self.reject_first and robot.step == 0:
                robot.path_length = 0
                robot.move_to(**args)
                robot.path_length = None
                payload["log"] = dict(result=dict(plan_status="Fail", success=False,
                                                 stop_reason="plan_failed", executed_steps=0))
            else:
                move = robot.move_to(**args)
                endpoint = list(move.target_xyz)
                distance = .02 if self.miss_first and robot.step == 1 else 0.
                endpoint[0] += distance
                self.poses[move.arm] = [*endpoint, *self.poses[move.arm][3:]]
                payload["log"] = dict(result=dict(plan_status="Success", success=True, final_dist_m=distance,
                                                 final_eef_xyz=endpoint, stop_reason="completed",
                                                 executed_steps=move.actions_used, waypoints=move.waypoints))
        elif name != "view_env_state":
            raise AssertionError("unexpected primitive")
        # This synthetic tool has zero offset. Observations and receipts must agree.
        poses = {f"{side}_{key}_pose": pose for side, pose in self.poses.items() for key in ("eef","tcp")}
        state = dict(robot_state=poses, episode_status=dict(take_action_cnt=robot.used, step_lim=100))
        return dict(**payload, step=robot.step, state=state)


TEST_POLICY = POLICY.replace("h.measurements.at(-1).delta",
    "(h.records.at(-1).state.interrupted?.stop === 'plan_failed' ? -.01 : h.measurements.at(-1).delta)")

TRACK = """
function observe(crops) {
  const col=crops.view.rgb[2].findIndex(p=>p[0]>100)
  return {effects:{visible:1}, anchors:{
    bar:{view:"view",rc:[2,col],band:.01,radius_m:.04}}}
}
"""
TRACK_BUILD = TRACK + """function build(){
    const root = new THREE.Group()
    root.name="bar"; root.position.z=1
    return {root,readout:{visible:1}}
}"""
TRACK_GRAPH = TRACK + """function build(){
    return {nodes:{bar:[0,0,1]},readout:{visible:1}}
}"""


def parameters(build):
    if build in (TRACK_BUILD,TRACK_GRAPH):
        return {"view":["head",0,0,5,5]}, """function propose() {
            return {action:"move_to",arm:"left",node:"bar",substeps:3,
                    approach:{axis:[0,0,1],tolerance_m:.001}}
        }"""
    return WINDOWS, TEST_POLICY


def cell(build, mode="program"):
    if mode == "base":
        return """def run(robo):
    robo.move_to("left",[.01,0,.8],substeps=3)
    print("one move")
"""
    refresh = "        s.reconstruct(source, windows, policy)" if mode == "snapshot" else ""
    windows, policy = parameters(build)
    return f"""def run(robo):
    s=robo.scene
    source,windows,policy = {build!r},{windows!r},{policy!r}
    s.reconstruct(source, windows, policy)
    for _ in range(2):
        d=s.propose()
        r=s.perform(d["ticket"])
{refresh}
        assert s.components()["status"]=="ready"
        if not r["receipt"]["reached"]:
            assert s.components()["interrupted"]["executed"]==r["receipt"]["actions_used"]
    print("two moves")
"""


def fixed_transport(source, callbacks, timeout, *, on_compiled):
    # Windows has no seccomp. Send only the known fixture packets, no Python eval.
    if source == cell(None, "base"):
        on_compiled(source.encode())
        dispatch(callbacks, ["robot.move_to", ["left",[.01,0,.8]], {"substeps":3}])
        return "one move\n"
    snapshot = source == cell(BUILD, "snapshot")
    build = BUILD if snapshot else {cell(b): b for b in (BUILD,GRAPH,TRACK_BUILD,TRACK_GRAPH)}[source]
    windows, policy = parameters(build)
    on_compiled(source.encode())
    dispatch(callbacks, ["scene.reconstruct", [build, windows, policy], {}])
    for _ in range(2):
        offer = dispatch(callbacks, ["scene.propose", [], {}])
        result = dispatch(callbacks, ["scene.perform", [offer["ticket"]], {}])
        if snapshot:
            dispatch(callbacks, ["scene.reconstruct", [build, windows, policy], {}])
        scene = dispatch(callbacks, ["scene.components", [], {}])
        assert scene["status"] == "ready"
        if not result["receipt"]["reached"]:
            assert scene["interrupted"]["executed"] == result["receipt"]["actions_used"]
    return "two moves\n"


@unittest.skipUnless(find_spec("pyrualean"), "PyRUA-Lean source required")
class Integrated(unittest.TestCase):
    def test_menu_matches_installed_native_defaults_and_preserves_explicit_values(self):
        from inspect import signature
        from pyrualean.robotwin import RobotwinRobot
        from jsrua.planning.choice import propose_menu
        from jsrua.runtime.feedback import History
        history = History(({},), (dict(idx=0, state={}, action=None),))
        for kind in ("move_to", "rotate_wrist", "release", "set_gripper"):
            params = signature(getattr(RobotwinRobot, kind)).parameters
            defaults = {k:p.default for k,p in params.items()
                        if k in ("val","steps","substeps") and p.default is not p.empty}
            intent = dict(action=kind, arm="left", node="bar")
            explicit = {k:None for k in defaults}
            commands = [intent.copy(), dict(intent, **explicit)]
            menu, _, _ = propose_menu([history], lambda *_:commands)
            self.assertEqual(menu, [dict(intent, **defaults), dict(intent, **explicit)])

    def test_program_budget_survives_prompt_projection(self):
        from pyrualean.arms import ArmToolkit
        from pyrualean.robotwin import RobotwinRobot
        card = SimpleNamespace(robot="robotwin", max_env_steps=100, render=lambda: "Current task")
        with tempfile.TemporaryDirectory() as tmp:
            for count in (1, 3):
                robot = RobotwinRobot(Backend(), primitives="no-vla")
                factory = toolkit(ArmToolkit, Path(tmp)/"trace", mode="base")
                tool = factory(robot, arm="program", workspace=Path(tmp), max_programs=count)
                prompt = episode_prompt(tool, card, {}, budget_s=60)
                self.assertIn("EXACTLY ONCE" if count == 1 else "at most 3 times", prompt)
                self.assertTrue(prompt.endswith("Current task"))

    def test_native_miss_new_observation_and_new_command(self):
        for mode in ("program", "graph"):
            self.run_case(mode, miss_first=True)

    def test_native_rejection_then_revised_proposal(self):
        for mode in ("program", "graph"):
            self.run_case(mode, reject_first=True)

    def test_calibrated_graph_to_native_motion(self):
        for mode in ("program","graph"):
            self.run_case(mode, track=True)

    def run_case(self, mode, blocked=False, path_length=None, miss_first=False, reject_first=False, track=False):
        from pyrualean.arms import ArmToolkit
        from pyrualean.robotwin import RobotwinRobot
        backend = Backend()
        backend.miss_first = miss_first
        backend.reject_first = reject_first
        if reject_first:
            backend.sensor.pixels[1] = backend.sensor.pixels[0]
        backend.sensor.path_length = path_length
        robot = RobotwinRobot(backend, primitives="no-vla")
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            log = root / "trace"
            factory = toolkit(ArmToolkit, log, mode=mode)
            tool = factory(robot, arm="program", workspace=root/"current")
            images = {}
            for cam in robot.CAMERAS:
                images[cam] = root / (cam+".png")
                images[cam].write_bytes(backend.artifact(cam+"_rgb.png"))
            card = SimpleNamespace(robot="robotwin", max_env_steps=100,
                                   render=lambda: "# Synthetic card\nRead the target.")
            prompt = episode_prompt(tool, card, images, budget_s=60)
            self.assertTrue(prompt.endswith(card.render()))
            self.assertEqual(prompt.count("s.reconstruct("), int(mode != "base"))
            self.assertEqual("robo.move_to(" in prompt, mode == "base")
            self.assertNotIn("world_map(", prompt)
            self.assertEqual("read-only run_program" in prompt, mode != "base")
            if mode != "base":
                self.assertNotIn("Initial head calibration", prompt)
                self.assertIn("head", prompt)
                self.assertIn("s.reconstruct", prompt)
                self.assertEqual("Edit previousNodes" in prompt, mode == "graph")
            self.assertEqual({s["name"] for s in tool.get_tools_spec()}, {"run_program","finish"})
            if sys.platform != "linux":
                stack.enter_context(patch("jsrua.backends.pyrua.program.execute", fixed_transport))
                stack.enter_context(patch("jsrua.scene.live.javascript", fixture_engine))
            if blocked:
                stack.enter_context(patch("jsrua.scene.live.javascript", side_effect=RuntimeError))
            variants = (TRACK_BUILD,TRACK_GRAPH) if track else (BUILD,GRAPH)
            code = cell(variants[int(mode=="graph")], mode)
            result = tool.execute_tool("run_program", dict(code=code)).result
            if blocked:
                self.assertEqual(result["status"], "error")
                self.assertEqual(backend.sensor.calls, [])
                return
            if mode == "base":
                self.assertEqual(result.get("stdout"), "one move\n", result)
                self.assertNotIn("scene_update", result)
                self.assertEqual(backend.sensor.calls, [[.01,0,.8]])
                return
            self.assertEqual(result.get("stdout"), "two moves\n", result)
            self.assertEqual(tool._program_evidence["compiled"], code.encode())
            self.assertEqual(result["env_steps"], (2-int(reject_first)) * (path_length or 3))
            self.assertEqual(result["scene_update"]["step"], 2)
            effect = result["scene_update"]["observation_effect"]
            if mode == "snapshot" or miss_first or reject_first:
                self.assertIsNone(effect)
            else:
                self.assertEqual(effect["step"], 1)
                self.assertEqual(effect["status"], "compared")
                self.assertEqual(effect["command_fields"], ["xyz"])
            targets = [r["kwargs"]["xyz"][0] for r in result["primitive_calls"] if r["tool"] == "move_to"]
            self.assertEqual(len(targets), 2)
            self.assertAlmostEqual(targets[0], .01, places=14)
            self.assertAlmostEqual(targets[1], -.01, places=14)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows if r["op"] == "js_build"], [0,1,2])
            self.assertEqual([r["selected"] for r in rows if r["op"] == "js_decision"],
                             [0,0] if track else [1,0])
            if track:
                self.assertEqual(effect["changed_anchors"], ["bar"])
                self.assertEqual(effect["changed_effects"], [])
                self.assertEqual([r["action"]["xyz"][2] for r in rows if r["op"]=="js_dispatch"], [.8,.8])
            ledger = [r.to_dict() for r in robot._ledger.records]
            audit = audit_scene_actions(rows, ledger)
            self.assertEqual([r["step"] for r in audit], [0,1])
            self.assertEqual([r["complete"] for r in audit], [not (miss_first or reject_first), True])
            self.assertEqual([r["step"] for r in rows if r.get("after_rejection")], [1] if reject_first else [])
            self.assertEqual([r["step"] for r in rows if r.get("after_miss")], [1] if miss_first else [])
            self.assertEqual([r["planned"] for r in audit], [0,3] if reject_first else [path_length or 3]*2)
            with self.assertRaises(ValueError):
                audit_scene_actions([dict(e,waypoints=0) if e["op"]=="js_receipt" else e
                                     for e in rows], ledger)
            with self.assertRaises(ValueError):
                audit_scene_actions([e for e in rows if e["op"] != "js_receipt"], ledger)
            next(r for r in ledger if r["stateful"])["kwargs"]["xyz"][0] = 42
            with self.assertRaises(ValueError):
                audit_scene_actions(rows, ledger)

    def test_build_revises_relation_from_executed_forecasts_only(self):
        from pyrualean.robotwin import RobotwinRobot
        from jsrua.scene.live import LiveScene
        from tests.unit.test_live import OBSERVER
        if sys.platform != "linux":
            engine = patch("jsrua.scene.live.javascript", fixture_engine)
            engine.start()
            self.addCleanup(engine.stop)
        source = OBSERVER + """
        function build(frame) {
          const t=frame.last_transition
          const a=t?.alternatives[0]?.error.delta
          const x=Number.isFinite(a) && Math.abs(a)<Math.abs(t.error.delta) ? .03 : 0
          const representation = CREATE
          return {...representation,readout:{direction:1},
              alternatives:[{...representation,readout:{direction:-1}}]}
        }"""
        policy = """
        function propose(h) {
          return [-.01,.01].map(dx=>({action:'move_to',arm:'left',node:'end',
                    offset:[dx,0,0],tip:'eef',substeps:3}))
        }
        function predict(h,a) {
          const origin=h.records.at(-1).state.nodes.end.matrix[12]
          return {delta:a.xyz[0]<origin ? .4 : .02*h.measurements.at(-1).direction}
        }
        function value(h,p) {return -Math.abs(p.delta)}
        """
        for mode,create in (("program", "(()=>{const root=new THREE.Group();"
                            "root.name='end';root.position.set(x,0,.8);return {root}})()"),
                            ("graph","{nodes:{end:[x,0,.8]}}")):
            for pixel, expected_x in ((1,.04),(3,.01)):
                with self.subTest(mode=mode, pixel=pixel):
                    backend, events = Backend(), []
                    robot = RobotwinRobot(backend, primitives="no-vla")
                    backend.sensor.pixels[1] = pixel
                    scene = LiveScene(robot,events.append,mode)
                    scene.reconstruct(source.replace("CREATE",create), WINDOWS, policy)
                    choice = scene.propose()
                    self.assertEqual(choice["selected"],1)
                    scene.perform(choice["ticket"])
                    t = scene.components()["last_transition"]
                    self.assertEqual(t["predicted"], {"delta":.02})
                    alt, = t["alternatives"]
                    self.assertEqual(alt["predicted"], {"delta":-.02})
                    self.assertAlmostEqual(alt["error"]["delta"], 0. if pixel == 1 else .04)
                    d = scene.propose()
                    self.assertIn("ticket", d)
                    self.assertAlmostEqual(d["candidates"][d["selected"]]["xyz"][0],expected_x)
                    scene.perform(d["ticket"])
                    np.testing.assert_allclose(backend.sensor.calls, [[.01,0,.8],[expected_x,0,.8]])
                    ledger = [r.to_dict() for r in robot._ledger.records]
                    audit = audit_scene_actions(events, ledger)
                    self.assertEqual([r["executed"] for r in audit], [3,3])
                    self.assertTrue(all(r["complete"] for r in audit))
                    forged = deepcopy(events)
                    next(e for e in forged if e["op"]=="js_decision")["alternatives"][0]["forecasts"][1]["delta"] = .3
                    with self.assertRaisesRegex(ValueError, "forecast observation mismatch"):
                        audit_scene_actions(forged,ledger)

    def test_program(self):
        self.run_case("program")

    def test_short_native_path_and_ledger(self):
        self.run_case("program", path_length=2)

    def test_base(self):
        self.run_case("base")

    def test_snapshot(self):
        self.run_case("snapshot")

    def test_graph(self):
        self.run_case("graph")

    def test_failed_launch_never_calls_robot(self):
        self.run_case("program", blocked=True)
