"""Only fixed, trusted fixtures run in-process. Production has no such switch."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import quickjs

from jsrua.backends.pyrua.program import capabilities
from jsrua.planning.choice import ReviewRule, readout_effect
from jsrua.perception.windows import separating_sites
from jsrua.runtime.javascript import StageRejected, javascript
from jsrua.runtime.receipts import audit_scene_actions
from jsrua.runtime.js_worker import Engine, bootstrap, stage_reply
from jsrua.scene.live import LiveScene


WINDOWS = {"view": ["head", 1, 1, 3, 3]}
# An arbitrary track in an artificial 5x5 image, no task labels or simulator state.
OBSERVER = """
function observe(crops) {
    const c=crops.view
    const p=unproject(c,1,c.rgb[1].findIndex(p=>p[0]>100))
    return {delta:p ? 2*p.x : null}
}
"""
BUILD = OBSERVER + """
function build(frame, memory) {
    const crop = frame.crops.view
    const col = crop.rgb[1].findIndex(p => p[0] > 100)
    const pos = unproject(crop, 1, col)
    const root = new THREE.Group()
    root.name = 'bar'
    root.position.copy(pos || new THREE.Vector3(0, 0, 1))
    const site = new THREE.Mesh(new THREE.BoxGeometry(.02, .02, .02))
    site.name = 'end'
    site.userData.site = true
    root.add(site)
    const delta = pos ? pos.x - (memory?.x ?? 0) : null
    return {root, memory:{x:pos?.x ?? null}, readout:{delta}}
}
"""
GRAPH = OBSERVER + """
function build(frame, memory, nodes) {
    const view = frame.crops.view
    const col = view.rgb[1].findIndex(p => p[0] > 100)
    const pos = unproject(view, 1, col)
    const matrix = new THREE.Matrix4().setPosition(pos).toArray()
    nodes.bar = {parent:null, site:false, matrix, bounds:null}
    const b = Math.fround(.01)
    nodes.end = {parent:'bar', site:true, matrix, bounds:[[-b,-b,-b],[b,b,b]]}
    return {nodes, memory:{x:pos.x}, readout:{delta:pos.x-(memory?.x ?? 0)}}
}
"""
POLICY = """
function propose(h) {
    const dx = h.records.at(-1).state.nodes.bar.matrix[12]
    return [-.01, .01].map(x => ({action:'move_to',arm:'left',node:'bar',tip:'eef',offset:[x-dx,0,-.2],substeps:3}))
}
function predict(h,a) {
    return {delta:h.measurements.at(-1).delta - a.xyz[0]}
}
function value(h,p) { return -Math.abs(p.delta) }
"""

COMPARE = """
function propose() {
    const intent = {action:'move_to',arm:'left',node:'bar',substeps:3}
    return {compare:[intent]}
}
function predict(h,a) { return {delta:-.02} }
function value(h,p) {
    if (arguments.length !== 2 || Object.keys(p).join() !== 'delta') throw Error()
    return -p.delta
}
"""


@lru_cache(1)
def library():
    return bootstrap()


@contextmanager
def fixture_engine(source, kind):
    yield Engine(library(), source, kind)


@dataclass
class Move:
    arm: str
    target_xyz: list
    actions_used: int
    waypoints: int
    reached: bool = True
    planned: bool = True
    stop_reason: str = "completed"
    terminated: bool = False
    truncated: bool = False


class Robot:
    def __init__(self):
        self.step, self.used = 0, 0
        self.calls, self.pixels = [], [3, 1, 3, 1, 3, 1]
        self.invalid = False
        self.partial = False
        self.path_length = None
        self.ended = False
        self._backend = SimpleNamespace(env_steps=lambda: self.used)
        self._ledger = Ledger()

    def state(self):
        hand = SimpleNamespace(eef_pos=[0,0,.8], tcp_pos=[0,0,.68],
                               eef_quat=[1,0,0,0], gripper=1.)
        return SimpleNamespace(step=self.step, arm=lambda side: hand, actions_left=100-self.used,
                               take_action_cnt=self.used, truncated=False, terminated=self.ended)

    def camera_meta(self, camera, *, step):
        assert step == self.step
        return dict(intrinsic_K=[[100,0,2],[0,100,2],[0,0,1]],
                    extrinsic_cv=np.eye(4)[:3].tolist())

    def image(self, camera, *, step):
        assert step == self.step
        image = np.zeros((5,5,3), np.uint8)
        image[2,self.pixels[step],0] = 200
        return image

    def depth(self, camera, *, step):
        assert step == self.step
        return np.full((5,5), np.nan if self.invalid else 1.)

    def world_map(self, *args, **kw):
        raise AssertionError("dense map access")

    def move_to(self, arm, xyz, substeps):
        self.calls.append(xyz)
        self.step += 1
        planned = substeps if self.path_length is None else min(self.path_length, substeps)
        used = planned - int(self.partial)
        self.used += used
        self._ledger.records.append(SimpleNamespace(stateful=True, tool="move_to", kwargs={"xyz":xyz},
                                                    ok=True, error=None, summary={}))
        return Move(arm, xyz, used, planned)

    def set_gripper(self, **kwargs):
        raise AssertionError("unexpected action")

    def _reported_success(self):
        return False

    def _summary_dict(self):
        return {"step": self.step}

    def _take_show_requests(self):
        return []


class Ledger:
    def __init__(self):
        self.records = []

    def __len__(self):
        return len(self.records)


class Loop(unittest.TestCase):
    def setUp(self):
        self.robot, self.log = Robot(), []
        self.scene = LiveScene(self.robot, self.log.append)
        self.robot.scene = self.scene
        p = patch("jsrua.scene.live.javascript", fixture_engine)
        p.start()
        self.addCleanup(p.stop)

    def build(self, source=BUILD, policy=POLICY):
        return self.scene.reconstruct(source, WINDOWS, policy)

    def test_measured_graph_changes_control_in_both_representations(self):
        observe = """
        function observe(crops) {
            const c=crops.view.rgb[2].findIndex(p=>p[0]>100)
            const target=c<0 ? null : {view:'view',rc:[2,c],band:.01,radius_m:.04}
            return {effects:{visible:1},anchors:{part:target}}
        }
        """
        variants = dict(
            program="""function build() {
                const root=new THREE.Group(), site=new THREE.Group()
                root.name='part'; root.position.z=1
                site.name='site'; site.position.x=.003; root.add(site)
                return {root,readout:{v:1}}
            }""",
            graph="""function build() {
                return {nodes:{part:[0,0,1],site:{parent:'part',local:[.003,0,0]}},readout:{v:1}}
            }""")
        policy = """function propose() {
            return {action:'move_to',node:'site',arm:'left',tip:'eef',substeps:2,
                    approach:{axis:[0,0,1],tolerance_m:.001}}
        }"""
        commands = []
        for mode, build in variants.items():
            robot, log = Robot(), []
            scene = LiveScene(robot, log.append, mode)
            scene.reconstruct(observe+build, {"view":["head",0,0,5,5]}, policy)
            first = scene.propose()
            scene.perform(first["ticket"])
            second = scene.propose()
            self.assertEqual(second["observation_effect"]["changed_effects"], [])
            self.assertEqual(second["observation_effect"]["changed_anchors"], ["part"])
            self.assertEqual(second["observation_effect"]["command_fields"], ["xyz"])
            self.assertAlmostEqual(second["observation_effect"]["delta_m"][0], -.02)
            self.assertAlmostEqual(second["nominal"]["xyz"][0], -.007)
            self.assertEqual(second["nominal"]["xyz"][2], .8)
            self.assertEqual(scene.components()["tracking"]["blocked"], [])
            commands.append(second["nominal"])
            ledger = [dict(tool="move_to", stateful=True, ok=True, env_steps=2,
                           kwargs={k:v for k,v in first["nominal"].items() if k!="action"})]
            self.assertEqual(len(audit_scene_actions(log,ledger)),1)
            broken = deepcopy(log)
            item = next(row for row in broken if row["op"]=="js_build")
            item["record"]["state"]["nodes"]["site"]["matrix"][12] += .01
            with self.assertRaisesRegex(ValueError, "anchor propagation"):
                audit_scene_actions(broken,ledger)
            robot.invalid = True
            scene.perform(second["ticket"])
            self.assertEqual(scene.components()["tracking"]["blocked"], ["part","site"])
            self.assertEqual(scene.propose()["abstain"], "unverified_anchor")
            with self.assertRaises(ValueError):
                scene.perform(second["ticket"])
        self.assertEqual(commands[0],commands[1])

    def test_measurement_cannot_be_fabricated_by_build(self):
        source = """
        globalThis.measureAnchors=()=>({part:[.02,0,1]})
        function observe(crops){
            return {effects:{v:1},anchors:{part:{view:'view',rc:[1,1],band:.01,radius_m:.05}}}
        }
        function build(frame){
            frame.anchors.part.xyz=[.02,0,1]
            const root=new THREE.Group();root.name='part';root.position.set(.03,0,1)
            return {root,readout:{v:1}}
        }"""
        data = self.build(source)
        self.assertEqual(data["nodes"]["part"]["matrix"][12:15], [0.,0.,1.])
        far = self.build(source.replace("radius_m:.05","radius_m:.01"))
        self.assertEqual(far["tracking"]["blocked"], ["part"])
        with self.assertRaisesRegex(ValueError, "anchor fields"):
            self.build(source.replace("radius_m:", "xyz:[0,0,1],radius_m:"))

    def test_fixed_intent_replay_rechecks_depth_and_labels_interventions(self):
        from jsrua.runtime.contrast import binding_effect
        from jsrua.perception.windows import capture
        source = """
        function observe(crops){return {effects:{v:1},anchors:{
            part:{view:'view',rc:[1,1],band:.01,radius_m:.05}}}}
        function build(){
            const root=new THREE.Group();root.name='part';root.position.set(.03,0,1)
            return {root,readout:{v:1}}
        }"""
        state = self.build(source)
        intent = dict(action="move_to",node="part",arm="left",tip="eef",substeps=5)
        crops = capture(self.robot, self.robot.state(), WINDOWS)["crops"]
        with patch("jsrua.runtime.contrast.javascript", fixture_engine):
            diff = binding_effect(state,intent,crops)
            self.assertFalse(diff["intervention"])
            self.assertTrue(diff["command_changed"])
            self.assertEqual(diff["raw"]["command"]["xyz"][0], .03)
            self.assertEqual(diff["corrected"]["command"]["xyz"][0], 0.)
            crops["view"]["depth"][1][1] = None
            with self.assertRaisesRegex(ValueError, "recorded anchors"):
                binding_effect(state,intent,crops)
            loss = binding_effect(state,intent,crops,intervention={"part":None})
            self.assertTrue(loss["intervention"])
            self.assertTrue(loss["permission_changed"])
            self.assertIsNone(loss["command_changed"])
        self.assertEqual(self.robot.calls,[])

    def test_planar_binding_rejects_clipping_and_lost_identity(self):
        source = """
        function observe(crops) {
            const spec={view:'view',rc:[2,2],normal:[0,0,1],band:.01,radius_m:.05}
            return {effects:{v:1},anchors:crops.view.rgb[2][1][0]?{}:{part:spec}}
        }
        function build(){return {nodes:{part:[.03,0,1]}, readout:{v:1}}}"""
        policy = """function propose(){
            return {action:'move_to',node:'part',arm:'left',tip:'eef',substeps:2,
                    approach:{axis:[0,0,1],tolerance_m:.001}}
        }"""
        scene = LiveScene(self.robot,self.log.append,"graph")
        args = (source, {"view":["head",0,0,5,5]}, policy)
        scene.reconstruct(*args)
        self.assertEqual(scene.propose()["abstain"],"unverified_anchor")
        self.robot.depth = lambda *a,**kw: np.pad(np.ones((3,3)),1,constant_values=2.)
        self.assertEqual(scene.reconstruct(*args)["tracking"]["blocked"],[])
        decision = scene.propose()
        np.testing.assert_allclose(decision["nominal"]["xyz"],[0,0,1],atol=1e-12)
        scene.perform(decision["ticket"])
        self.assertEqual(scene.propose()["abstain"],"unverified_anchor")

    def test_motion_changes_before_next_program(self):
        api = capabilities(self.robot)
        self.assertTrue({"scene.propose","scene.perform","scene.reconstruct"} <= api.keys())
        for name in ("robot.world_map","robot.move_to","scene.program","scene.log","scene.robot"):
            self.assertNotIn(name, api)
        start = api["scene.reconstruct"](BUILD, WINDOWS, POLICY)
        self.assertEqual(start["nodes"]["end"]["parent"], "bar")
        self.assertAlmostEqual(start["nodes"]["end"]["matrix"][12], .01)
        self.assertEqual(start["evidence"]["end/view"]["residual_m"], 0)
        first = api["scene.propose"]()
        self.assertEqual(self.robot.calls, [])
        self.assertEqual(first["selected"], 1)
        self.assertTrue(first["without"]["delta"]["tied"])
        result = api["scene.perform"](first["ticket"])
        self.assertEqual(result["scene"]["step"], 1)
        self.assertAlmostEqual(result["scene"]["error"]["delta"], -.02)
        self.assertEqual(self.robot.calls, [[.01, 0, .8]])
        second = api["scene.propose"]()
        self.assertEqual(second["selected"], 0)
        api["scene.perform"](second["ticket"])
        self.assertEqual(self.robot.calls[-1], [-.01, 0, .8])
        self.assertEqual([r["step"] for r in self.log if r["op"]=="js_build"], [0,1,2])
        self.assertEqual(len({r["sources"] for r in self.log if r["op"]=="js_build"}), 1)

    def test_editable_graph_has_equal_information_and_can_match(self):
        graph = LiveScene(Robot(), self.log.append, "graph")
        graph.reconstruct(GRAPH, WINDOWS, POLICY)
        self.build()
        for _ in range(2):
            self.assertEqual(graph.history, self.scene.history)
            for s in (self.scene,graph):
                s.perform(s.propose()["ticket"])
        self.assertEqual(self.robot.calls, graph.robot.calls)

    def test_graph_normalizes_flat_transforms_before_three_serialization(self):
        graph = LiveScene(Robot(), self.log.append, "graph")
        source = GRAPH.replace("const b =", """
            const part = new THREE.Object3D()
            part.position.copy(pos)
            part.userData.site = true
            nodes.part = part
            nodes.point = pos.toArray()
            nodes.child = {xyz:pos.toArray(),parent:'bar'}
            const b =""")
        nodes = graph.reconstruct(source, WINDOWS, POLICY)["nodes"]
        for key in ("part", "point", "child"):
            self.assertEqual(nodes[key]["matrix"], nodes["bar"]["matrix"])
        self.assertTrue(nodes["part"]["site"])
        self.assertEqual(nodes["child"]["parent"], "bar")
        with self.assertRaises(Exception) as error:
            graph.reconstruct(source.replace("part.position", "part.add(new THREE.Group());part.position"),
                              WINDOWS, POLICY)
        self.assertIn("detached node", str(error.exception))

    def test_effects_are_camera_only_and_survive_reseeding(self):
        source = BUILD.replace("const c=crops.view", """
            if (arguments.length !== 1 || Object.keys(crops).join() !== 'view') throw Error()
            const c=crops.view""")
        self.build(source)
        result = self.scene.perform(self.scene.propose()["ticket"])
        state = self.scene.reconstruct(source, WINDOWS, POLICY, memory={"x":.1})
        self.assertEqual(len(self.scene.history.records), 2)
        transition = state["last_transition"]
        self.assertEqual(transition, result["scene"]["last_transition"])
        self.assertAlmostEqual(transition["change"]["delta"], -.04)
        self.assertAlmostEqual(transition["observed"]["delta"], -.02)
        self.assertAlmostEqual(transition["error"]["delta"], -.02)

    def test_no_command_echo_or_unmeasured_forecast(self):
        self.build(policy=POLICY.replace("h.measurements.at(-1).delta - ", ""))
        self.assertEqual(self.scene.propose()["abstain"], "command_echo")
        self.build(policy=POLICY.replace("delta:", "proxy:"))
        with self.assertRaisesRegex(ValueError, "outside measured"):
            self.scene.propose()
        self.assertFalse(self.robot.calls)

    def test_forecast_beats_persistence_once_then_observation_stops_motion(self):
        for mode, source in (("program", BUILD), ("graph", GRAPH)):
            with self.subTest(mode=mode):
                robot, log = Robot(), []
                scene = LiveScene(robot, log.append, mode)
                scene.reconstruct(source, WINDOWS, COMPARE)
                first = scene.propose()
                self.assertEqual(first["basis"], "improvement")
                self.assertAlmostEqual(first["reference_score"], -.02)
                self.assertEqual(first["scores"], (.02,))
                scene.perform(first["ticket"])
                self.assertAlmostEqual(scene.components()["last_transition"]["error"]["delta"], 0)
                stopped = scene.propose()
                self.assertEqual(stopped["abstain"], "no_predicted_gain")
                self.assertNotIn("ticket", stopped)
                self.assertEqual(len(robot.calls), 1)
                call = dict(stateful=True, tool="move_to", ok=True, env_steps=3,
                            kwargs=dict(arm="left", xyz=robot.calls[0], substeps=3))
                self.assertEqual(len(audit_scene_actions(log, [call])), 1)
                for change in (dict(reference_score=None), dict(reference_score=.03),
                               dict(basis="relation"), dict(reference_score=float("nan"))):
                    with self.assertRaises(ValueError):
                        audit_scene_actions([dict(r, **change) if r["op"]=="js_decision"
                                             and r["step"]==0 else r for r in log], [call])

    def test_reference_compares_every_interpretation_and_rejects_worse_or_missing(self):
        source = BUILD.replace("return {root,", """
            return {root, alternatives:[{root:root.clone(),readout:{delta:-delta}}],""")
        policy = COMPARE.replace("delta:-.02", "delta:-3*h.measurements.at(-1).delta")
        self.build(source, policy)
        offer = self.scene.propose()
        self.assertGreater(offer["scores"][0], offer["reference_score"])
        self.assertLess(offer["alternatives"][0]["scores"][0], offer["reference_score"])
        self.assertEqual(offer["abstain"], "no_predicted_gain")
        self.assertNotIn("ticket", offer)
        self.build(policy=COMPARE.replace("delta:-.02", "delta:null"))
        self.assertEqual(self.scene.propose()["abstain"], "missing")
        self.build(policy=COMPARE.replace("delta:-.02", ""))
        with self.assertRaisesRegex(ValueError, "forecast outside"):
            self.scene.propose()
        self.assertEqual(self.robot.calls, [])

    def test_ranked_winner_can_lose_to_unchanged_measurements(self):
        menu = POLICY.replace("return [-.01", "return {compare:[-.01").replace(
            "substeps:3}))", "substeps:3}))}")
        self.build(policy=menu.replace("h.measurements.at(-1).delta", ".05"))
        decision = self.scene.propose()
        self.assertFalse(decision["tied"])
        self.assertEqual(decision["abstain"], "no_predicted_gain")
        self.assertNotIn("ticket", decision)
        self.assertFalse(self.robot.calls)

    def test_repeated_move_requires_review_even_across_rebuild(self):
        policy = POLICY.replace("h.measurements.at(-1).delta", ".02")
        self.build(policy=policy)
        for _ in range(2):
            result = self.scene.perform(self.scene.propose()["ticket"])
        motion = result["scene"]["last_transition"]["movement"]
        self.assertEqual(motion["remaining_m"], [.01,0,0])
        self.assertEqual(motion["delta_m"], [0,0,0])
        self.build(BUILD+" ", policy)
        decision = self.scene.propose()
        self.assertEqual(decision["abstain"], "repeated_move")
        self.assertNotIn("ticket", decision)
        self.assertEqual(len(self.robot.calls), 2)
        self.scene.begin()
        self.assertIn("ticket", self.scene.propose())

    def test_equal_effects_cannot_be_bypassed_with_prefer(self):
        policy = POLICY.replace("h.measurements.at(-1).delta - a.xyz[0]", "h.effects.at(-1).delta")
        self.build(policy=policy)
        self.assertNotIn("ticket", self.scene.propose())
        self.build(policy=policy + "function prefer(h,a){return a.xyz[0]}")
        offer = self.scene.propose()
        self.assertEqual(offer["abstain"], "tie")
        self.assertNotIn("ticket", offer)
        self.assertEqual(offer["scores"][0], offer["scores"][1])
        self.build()
        offer = self.scene.propose()
        self.scene.perform(offer["ticket"])
        call = dict(stateful=True, tool="move_to", ok=True, env_steps=3,
                    kwargs=dict(arm="left", xyz=[.01,0,.8], substeps=3))
        audit_scene_actions(self.log, [call])
        with self.assertRaisesRegex(ValueError, "observation mismatch"):
            audit_scene_actions([*self.log[:-1],dict(self.log[-1],error={})], [call])
        with self.assertRaisesRegex(ValueError, "preference"):
            audit_scene_actions([dict(r,preference=[3,1]) if r.get("basis")=="forecast"
                                 else r for r in self.log], [call])

    def test_freeze_measurement_preserves_candidates_and_does_not_move(self):
        self.build()
        self.scene.perform(self.scene.propose()["ticket"])
        self.scene.propose()
        _, recorded, *_ = self.scene.pending
        with fixture_engine(POLICY, "policy") as evaluate:
            effect = readout_effect(self.scene.history, recorded, evaluate)
        self.assertTrue(effect["changed"])
        self.assertEqual((effect["selected"], effect["frozen"]), (0,1))
        self.assertEqual(self.robot.calls, [[.01,0,.8]])

    def test_editing_one_frame_does_not_advance_memory(self):
        before = self.build()
        after = self.build()
        self.assertEqual(before["readout"], after["readout"])
        self.assertEqual(len(self.scene.history.records), 1)

    def test_uninitialized_is_distinct_from_an_empty_object_in_both_modes(self):
        for mode, geometry in (("program", "root"), ("graph", "nodes:{bar:[0,0,1]}")):
            with self.subTest(mode=mode):
                robot = Robot()
                scene = LiveScene(robot, self.log.append, mode)
                source = OBSERVER + """
                function build(frame, memory) {
                    const root = new THREE.Group()
                    root.name = 'bar'
                    root.position.z = 1
                    return {%s, memory:{}, readout:{delta:memory === null ? 1 : -1}}
                }""" % geometry

                def read(**kwargs):
                    return scene.reconstruct(source, WINDOWS, POLICY, **kwargs)["readout"]["delta"]
                self.assertEqual(read(), 1)
                self.assertEqual(read(), 1)
                scene.perform(scene.propose()["ticket"])
                self.assertEqual(read(), -1)
                source += " "
                self.assertEqual(read(memory={}), -1)
                source += " "
                self.assertEqual(read(), 1)

    def test_memory_can_be_cleared_without_removing_bounds(self):
        for source, mode in ((BUILD,"program"), (GRAPH,"graph")):
            scene = LiveScene(Robot(), self.log.append, mode)
            start = source.index("memory:{")
            end = source.index("}",start)+1
            def load(value):
                return scene.reconstruct(source[:start]+"memory:"+value+source[end:],
                                         WINDOWS, POLICY, memory={"x":.1})
            load("null")
            self.assertIsNone(scene.memory)
            scene.perform(scene.propose()["ticket"])
            self.assertAlmostEqual(scene.components()["readout"]["delta"], -.01)
            with self.assertRaisesRegex(ValueError,"memory object"):
                load("[]")
            with self.assertRaisesRegex(ValueError,"memory budget"):
                load("{x:'a'.repeat(8192)}")

    def test_native_release_defaults_are_explicit_in_the_ticket(self):
        template = "function propose(){return {action:'release',arm:'left',node:'bar' EXTRA}}"
        for extra, steps in (("",10),(",steps:12",12)):
            self.build(policy=template.replace(" EXTRA",extra))
            offer = self.scene.propose()
            self.assertEqual(offer["candidates"], (
                dict(action="release", arm="left", val=1., steps=steps),))
            self.assertEqual(offer["intents"][0]["val"],1.)
        for invalid in (",val:null",",val:-1",",steps:0"):
            self.build(policy=template.replace(" EXTRA",invalid))
            with self.assertRaises(ValueError):
                self.scene.propose()
        self.assertEqual(self.robot.calls, [])

    def test_model_initialization_never_overrides_a_seed_or_retries_bad_output(self):
        source = BUILD.replace("const crop =", "memory ||= {x:.5}; const crop =").replace(
            "(memory?.x ?? 0)", "memory.x")
        self.assertAlmostEqual(self.build(source)["readout"]["delta"], -.49)
        with self.assertRaisesRegex(quickjs.JSException, "nonfinite"):
            self.scene.reconstruct(source, WINDOWS, POLICY, memory={})
        self.assertFalse(self.scene.ready)
        self.assertEqual(self.robot.calls, [])

    def test_snapshot_needs_resubmission_to_recover(self):
        self.scene = LiveScene(self.robot, self.log.append, "snapshot")
        self.build()
        self.assertIsNone(self.scene.source)
        self.scene.perform(self.scene.propose()["ticket"])
        with self.assertRaises(ValueError):
            self.scene.propose()
        self.build()
        self.assertEqual(self.scene.propose()["selected"], 0)

    def test_missing_or_tied_abstains(self):
        self.robot.invalid = True
        self.build()
        self.assertEqual(self.scene.propose()["abstain"], "missing")
        self.assertIsNone(self.scene.components()["evidence"]["end/view"]["observed_m"])
        self.robot.invalid = False
        self.build(policy=POLICY.replace("-Math.abs(p.delta)", "0"))
        self.assertNotIn("ticket", self.scene.propose())
        self.assertFalse(self.robot.calls)

    def test_check_view_is_read_after_build_and_changes_the_control(self):
        source = BUILD.replace("return {root,", """
            if(Object.values(frame.crops).some(w => w.camera !== 'head')) throw Error()
            const alt = root.clone()
            alt.children[0].position.z += .04
            return {root, alternatives:[{root:alt, readout:{delta:-delta}}],""")
        policy = POLICY.replace("h.measurements.at(-1).delta",
                                """(h.records.at(-1).state.evidence['end/check']
                                ? 1.02-h.records.at(-1).state.evidence['end/check'].observed_m
                                : h.measurements.at(-1).delta)""")
        observed = []
        check_depth = 1.04
        def depth(cam, *, step):
            observed.append(cam)
            return np.full((5, 5), check_depth if cam == "left_wrist" else 1.)
        self.robot.depth = depth
        view = self.scene.reconstruct(source, WINDOWS, policy, check_camera="left_wrist")
        self.assertEqual(observed, ["head"])
        choice = self.scene.propose()
        self.assertEqual(observed, ["head", "left_wrist"])
        self.assertAlmostEqual(choice["checks"][0]["end/check"]["residual_m"], .04)
        self.assertEqual(choice["separating"], [{"branches":[0,1], "sites":["end/check"]}])
        self.assertEqual(view["evidence"]["end/view"]["residual_m"], 0)
        self.assertEqual(choice["initial"], [1,0])
        self.assertEqual(choice["selected"], 0)
        self.assertIn("ticket", choice)
        self.assertEqual(choice["candidates"], choice["alternatives"][0]["candidates"])
        self.assertFalse(self.robot.calls)
        self.scene.perform(choice["ticket"])
        call = dict(stateful=True, tool="move_to", ok=True, env_steps=3,
                    kwargs=dict(arm="left", xyz=self.robot.calls[0], substeps=3))
        actual, = audit_scene_actions(self.log, [call])
        self.assertTrue(actual["changed_primary"])
        self.assertTrue(actual["reviewed"])
        for change in (dict(separating=[]), dict(scores=[0,1]),
                       dict(sources=["altered"]), dict(step=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_scene_actions([dict(r, **change) if r["op"] == "js_decision" else r
                                     for r in self.log], [call])
        with self.assertRaises(ValueError):
            audit_scene_actions([dict(r, votes=[dict(r["votes"][0], scores=[1,0]), r["votes"][1]])
                                 if r["op"] == "js_before_review" else r for r in self.log], [call])
        self.assertEqual(self.scene.previous_review["step"], 0)
        np.testing.assert_allclose(self.robot.calls, [[-.01,0,.8]], atol=1e-12)
        self.scene.reconstruct(source, WINDOWS, POLICY, check_camera="left_wrist")
        self.assertEqual(self.scene.propose()["abstain"], "disagreement")
        for check_depth in (.98, 1.20, np.nan):
            self.scene.reconstruct(source, WINDOWS, policy, check_camera="left_wrist")
            choice = self.scene.propose()
            self.assertEqual(choice["abstain"], "indistinguishable")
            self.assertNotIn("ticket", choice)
        with self.assertRaises(ValueError):
            self.scene.reconstruct(source, WINDOWS, policy, check_camera="head")

    def test_no_query_for_action_irrelevant_ambiguity(self):
        source = BUILD.replace("return {root,", """
            return {root, alternatives:[{root, readout:{delta:delta*2}}],""")
        self.scene.reconstruct(source, WINDOWS, POLICY, check_camera="left_wrist")
        with patch.object(self.robot, "depth", side_effect=AssertionError):
            vote = self.scene.propose()
        self.assertEqual(vote["initial"], [1,1])
        self.assertIn("ticket", vote)

    def test_review_budgets_and_three_scene_disagreement(self):
        self.assertFalse(ReviewRule("never").request(0,"disagreement",0))
        self.assertTrue(ReviewRule("always").request(0,None,0))
        self.assertFalse(ReviewRule(budget=1).request(1,"disagreement",1))
        self.assertTrue(ReviewRule("scheduled",frozenset([3])).request(3,None,0))
        with self.assertRaises(ValueError):
            ReviewRule("scheduled",frozenset([-1]))
        data = [{"a":dict(support=s)} for s in ("consistent","free","foreground")]
        pairs = separating_sites(data, [0,1,1])
        self.assertEqual([p["sites"] for p in pairs], [["a"],[]])

    def test_triangulation_uses_only_matched_pixels(self):
        source = """
        function observe(crops) {return {error:crops.view.depth[1][1]}}
        function build(f) {
            const [a,b] = [f.crops.view, f.crops.other]
            const fit = fitSite([[a,1,1],[b,1,0]])
            if (fitSite([[a,1,1],[a,1,0]]) !== null ||
                fitSite([[a,1,1],[b,1,1]]) !== null) throw Error()
            const root = new THREE.Group()
            root.name = "feature"
            root.position.copy(fit.point)
            return {root,readout:{error:Math.max(...fit.error_px)}}
        }"""
        self.robot.invalid = True
        original = self.robot.camera_meta
        def meta(camera, *, step):
            m = original(camera, step=step)
            if camera == "right_wrist":
                m["extrinsic_cv"][0][3] = -.01
            return m
        self.robot.camera_meta = meta
        windows = dict(WINDOWS, other=["right_wrist",1,1,3,3])
        result = self.scene.reconstruct(source, windows, POLICY)
        self.assertAlmostEqual(result["nodes"]["feature"]["matrix"][14],1)
        self.assertAlmostEqual(result["readout"]["error"],0)
        self.assertFalse(self.robot.calls)

    def test_camera_budget_cannot_be_reset_by_editing_scene(self):
        self.scene = LiveScene(self.robot, self.log.append, review=ReviewRule("always",budget=1))
        for _ in range(2):
            self.scene.reconstruct(BUILD, WINDOWS, POLICY, check_camera="right_wrist")
            self.scene.propose()
        self.assertEqual(self.scene.queries,1)

    def test_gripper_and_episode_boundaries(self):
        policy = POLICY.replace("action:'move_to',arm:'left',node:'bar',tip:'eef',offset:[x-dx,0,-.2],substeps:3",
                                 "action:'set_gripper',arm:'left',node:'bar',val:x>0?1:0,steps:3")
        policy = policy.replace("a.xyz[0]", "(a.val*.02-.01)")
        def grip(arm, val, steps):
            self.robot.used += steps
            self.robot.step += 1
            return SimpleNamespace(arm=arm, target=val, actions_used=steps,
                                   stop_reason="completed", terminated=False, truncated=False)
        self.robot.set_gripper = grip
        self.build(policy=policy)
        self.scene.perform(self.scene.propose()["ticket"])
        self.assertEqual(self.scene.history.records[-1]["action"]["val"], 1)
        other = LiveScene(Robot(), self.log.append)
        self.assertFalse(other.ready)
        self.assertIsNone(other.history)
        self.assertFalse(other.nodes)
        self.scene.begin()
        self.assertEqual(self.scene.components()["step"], 1)

    def test_replay_and_forged_ticket_cannot_move(self):
        self.build()
        first = self.scene.propose()
        with self.assertRaises(ValueError):
            self.scene.perform("invented")
        with self.assertRaises(ValueError):
            self.scene.perform(first["ticket"])
        second = self.scene.propose()
        self.scene.perform(second["ticket"])
        with self.assertRaises(ValueError):
            self.scene.perform(second["ticket"])
        self.assertEqual(len(self.robot.calls), 1)

    def test_invalidation_and_partial(self):
        self.build()
        offer = self.scene.propose()
        self.build()
        with self.assertRaises(ValueError):
            self.scene.perform(offer["ticket"])
        self.robot.partial = True
        offer = self.scene.propose()
        actual = self.scene.perform(offer["ticket"])
        self.assertEqual(actual["scene"]["status"], "inspect_receipt")
        self.assertAlmostEqual(actual["stopped"]["delta"], -.02)
        self.assertIsNone(actual["scene"]["last_transition"])
        for request in (lambda:self.scene.perform(offer["ticket"]), self.scene.propose, self.build):
            with self.assertRaises(ValueError):
                request()
        self.assertEqual(len(self.robot.calls),1)
        self.log.append(dict(op="js_program"))
        self.scene.begin()
        restarted = self.build()
        self.assertEqual(restarted["interrupted"]["observed"], actual["stopped"])
        self.assertEqual(restarted["interrupted"]["executed"], 2)
        call = dict(stateful=True, tool="move_to", ok=True, env_steps=2,
                    kwargs=dict(arm="left", xyz=[.01,0,.8], substeps=3))
        audit_scene_actions(self.log, [call])
        with self.assertRaisesRegex(ValueError, "stop evidence"):
            audit_scene_actions([r for r in self.log if r["op"]!="js_stop_observation"], [call])
        self.assertIsNone(restarted["last_transition"])
        self.assertIsNone(self.scene.history.records[-1]["action"])
        self.assertEqual(len(self.scene.history.records), 1)

    def missed_path(self, robot, **overrides):
        original, move = robot.state, robot.move_to
        ledger = []

        def measured():
            state = original()
            arm = state.arm("left")
            if state.step:
                arm.eef_pos = [.04, 0, .8]
            return state

        def miss(**args):
            receipt = move(**args)
            pos = measured().arm("left").eef_pos
            distance = float(np.linalg.norm(np.subtract(args["xyz"], pos)))
            receipt.reached = False
            receipt.final_eef_pos, receipt.final_dist_m = pos, distance
            for key, value in overrides.items():
                setattr(receipt, key, value)
            ledger.append(dict(stateful=True, tool="move_to", kwargs=args, ok=True,
                               env_steps=receipt.actions_used, summary=dict(
                                   final_eef_xyz=pos, final_dist_m=distance, success=True,
                                   plan_status="Success", executed_steps=receipt.actions_used,
                                   stop_reason="completed")))
            return receipt
        robot.state, robot.move_to = measured, miss
        return ledger

    def rejected_path(self, **changes):
        robot, ledger = self.robot, []
        robot.path_length = 0
        robot.pixels = [3]*4
        move = robot.move_to
        def reject(**args):
            result = move(**args)
            result.planned = result.reached = False
            result.stop_reason = "plan_failed"
            for key, value in changes.items():
                setattr(result, key, value)
            ledger.append(dict(stateful=True, tool="move_to", kwargs=args, ok=True,
                               env_steps=0, summary=dict(success=False, plan_status="Fail",
                                                        executed_steps=0, stop_reason="plan_failed")))
            return result
        robot.move_to = reject
        return ledger

    def test_retained_scene_no_edge_or_retry(self):
        ledger = self.rejected_path()
        start = self.build()
        ticket = self.scene.propose()["ticket"]
        result = self.scene.perform(ticket)
        self.assertFalse(result["receipt"].planned)
        current = self.scene.components()
        self.assertEqual(current["readout"], start["readout"])
        self.assertIsNone(current["last_transition"])
        self.assertIsNone(current["interrupted"]["observed"])
        with self.assertRaises(ValueError):
            self.scene.perform(ticket)
        self.assertEqual(self.scene.propose()["abstain"], "rejected_pose")
        self.assertEqual(len(self.robot.calls), 1)
        self.assertFalse(audit_scene_actions(self.log, ledger)[0]["complete"])
        for field, value in (("plan_status","Success"),("success",True),("executed_steps",1)):
            bad = deepcopy(ledger)
            bad[0]["summary"][field] = value
            with self.assertRaisesRegex(ValueError, "rejection"):
                audit_scene_actions(self.log, bad)
        for field, value in (("after_rejection",False),("readout",{}),("sources",[])):
            bad = deepcopy(self.log)
            next(r for r in bad if r.get("after_rejection"))[field] = value
            with self.assertRaises(ValueError):
                audit_scene_actions(bad, ledger)

    def test_rejection_requires_exact_evidence(self):
        for variant in ("rgb","depth","arm","planned","terminated","stop","waypoints"):
            robot, log = Robot(), []
            self.robot = robot
            changes = {"planned":dict(planned=True), "terminated":dict(terminated=True),
                       "stop":dict(stop_reason="cancelled"), "waypoints":dict(waypoints=1)}
            self.rejected_path(**changes.get(variant, {}))
            scene = LiveScene(robot, log.append)
            scene.reconstruct(BUILD, WINDOWS, POLICY)
            ticket = scene.propose()["ticket"]
            if variant == "rgb":
                robot.pixels[1] = 1
            if variant == "depth":
                robot.invalid = True
            if variant == "arm":
                original = robot.state
                def changed():
                    state = original()
                    state.arm("right").gripper = .9
                    return state
                robot.state = changed
            self.assertEqual(scene.perform(ticket)["scene"]["status"], "inspect_receipt", variant)
            with self.assertRaises(ValueError):
                scene.propose()

    def test_two_rejections_stop(self):
        ledger = self.rejected_path()
        self.build(policy=POLICY.replace("h.measurements.at(-1).delta",
            "(h.records.at(-1).state.interrupted ? -.01 : .01)"))
        for status in ("ready","inspect_receipt"):
            result = self.scene.perform(self.scene.propose()["ticket"])
            self.assertEqual(result["scene"]["status"], status)
        self.assertEqual([r["executed"] for r in audit_scene_actions(self.log,ledger)], [0,0])

    def test_miss_rebuilds_both_modes_once_without_acting_or_scoring(self):
        for mode, source in (("program", BUILD), ("graph", GRAPH)):
            robot, log = Robot(), []
            ledger = self.missed_path(robot)
            robot.path_length = 2
            scene = LiveScene(robot, log.append, mode)
            scene.reconstruct(source, WINDOWS, POLICY)
            first = scene.propose()
            result = scene.perform(first["ticket"])
            self.assertEqual(result["scene"]["status"], "ready")
            self.assertIsNotNone(result["scene"]["interrupted"])
            self.assertFalse(result["receipt"].reached)
            self.assertEqual(len(robot.calls), 1)
            current = scene.components()
            self.assertEqual(current["readout"], {"delta": -.01})
            self.assertEqual(current["interrupted"]["observed"], current["effects"])
            self.assertEqual(current["endpoints"], {})
            self.assertIsNone(current["last_transition"])
            self.assertEqual(len(scene.history.records), 1)
            self.assertIsNone(scene.history.records[-1]["action"])
            with self.assertRaises(ValueError):
                scene.perform(first["ticket"])
            second = scene.propose()
            self.assertIsNone(second["observation_effect"])
            self.assertEqual(second["nominal"]["xyz"], [-.01,0,.8])
            again = scene.perform(second["ticket"])
            self.assertEqual(again["scene"]["status"], "inspect_receipt")
            with self.assertRaises(ValueError):
                scene.propose()
            self.assertEqual([x["complete"] for x in audit_scene_actions(log, ledger)], [False,False])
            for field, value in (("success",False), ("plan_status","Failed"), ("executed_steps",1),
                                 ("final_eef_xyz",None), ("final_dist_m",.01)):
                bad = deepcopy(ledger)
                bad[0]["summary"][field] = value
                with self.assertRaisesRegex(ValueError, "restart"):
                    audit_scene_actions(log, bad)
            bad = deepcopy(log)
            next(r for r in bad if r.get("after_miss"))["after_miss"] = False
            with self.assertRaisesRegex(ValueError, "restart"):
                audit_scene_actions(bad, ledger)

    def test_miss_needs_full_plan_consistent_endpoint_and_valid_camera(self):
        for overrides in (dict(final_dist_m=.01), dict(final_eef_pos=None),
                          dict(final_eef_pos=[.05,0,.8]), dict(planned=False),
                          dict(terminated=True), dict(stop_reason="aborted"), {}):
            robot = Robot()
            self.missed_path(robot, **overrides)
            scene = LiveScene(robot, lambda row: None)
            scene.reconstruct(BUILD, WINDOWS, POLICY)
            if not overrides:
                robot.partial = True
            result = scene.perform(scene.propose()["ticket"])
            self.assertEqual(result["scene"]["status"], "inspect_receipt")
            with self.assertRaises(ValueError):
                scene.propose()
        self.missed_path(self.robot)
        self.build()
        self.robot.invalid = True
        self.assertEqual(self.scene.perform(self.scene.propose()["ticket"])["scene"]["status"],
                         "inspect_receipt")

    def test_native_short_plan_is_complete_only_when_all_waypoints_execute(self):
        self.robot.path_length = 2
        self.build()
        result = self.scene.perform(self.scene.propose()["ticket"])
        self.assertEqual(result["scene"]["status"], "ready")
        self.assertEqual(result["receipt"].actions_used, 2)
        self.robot.partial = True
        result = self.scene.perform(self.scene.propose()["ticket"])
        self.assertEqual(result["scene"]["status"], "inspect_receipt")
        self.assertEqual(result["receipt"].actions_used, 1)
        with self.assertRaises(ValueError):
            self.scene.propose()

    def test_stale_and_ended(self):
        self.build()
        ticket = self.scene.propose()["ticket"]
        self.robot.step += 1
        with self.assertRaises(ValueError):
            self.scene.perform(ticket)
        self.robot.ended = True
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual(self.robot.calls, [])

    def test_no_fallback_after_refresh_error(self):
        self.build()
        ticket = self.scene.propose()["ticket"]
        with patch("jsrua.scene.live.javascript", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.scene.perform(ticket)
        self.assertFalse(self.scene.ready)
        with self.assertRaises(ValueError):
            self.scene.propose()
        self.assertEqual(len(self.robot.calls), 1)

    def test_reject_invalid_requests_and_duplicate_ids(self):
        for windows in ({"a":["../head",0,0,1,1]}, {"a":["head",0,0,90,100]},
                        {"a":["head",0,0,6,1]}):
            with self.assertRaises(ValueError):
                self.scene.reconstruct(BUILD, windows, POLICY)
        with self.assertRaises(Exception):
            self.build(BUILD.replace("'end'", "'bar'"))
        self.assertFalse(self.scene.ready)
        self.assertFalse(self.robot.calls)

    def test_scene_context_is_fresh_and_limited(self):
        with fixture_engine("function build(){while(true){}}", "scene") as run:
            with self.assertRaisesRegex(Exception, "interrupted"):
                run("build")
        code = POLICY.replace("-Math.abs(p.delta)", """[typeof process,typeof require,typeof fetch,
            typeof robot,typeof build,typeof input.private,typeof globalThis.leak].join('|')
            + (globalThis.leak=1)""")
        with fixture_engine(code, "policy") as run:
            for _ in range(2):
                self.assertEqual(run("value", {}, {}), "|".join(["undefined"]*7)+"1")

    def test_only_fixed_diagnostics_reach_scene_summary(self):
        from hashlib import sha256
        marker = "private_marker"
        for expr, category in (("return {offset:[0,0,NaN]}", "number"),
                               ("return undefined.private_marker", "property"),
                               ("throw Error('private_marker')", "script")):
            source = "function propose(){" + expr + "}"
            self.build(policy=source)
            with fixture_engine(source, "policy") as vm:
                packet = stage_reply(vm, "propose", [{}, []])
            self.assertEqual(packet, ["rejected", category])
            receipt = ["compiled", sha256(source.encode()).hexdigest(), "policy"]
            with patch("jsrua.scene.live.javascript", javascript), \
                    patch("jsrua.runtime.javascript.sys.platform", "linux"), \
                    patch("jsrua.runtime.javascript.subprocess.Popen"), \
                    patch("jsrua.runtime.javascript.transfer", side_effect=[receipt, packet]):
                with self.assertRaises(StageRejected):
                    self.scene.propose()
            self.assertTrue(self.scene.summary()["check"].startswith("propose - "))
            self.assertNotIn(marker, str(self.scene.summary()))
            self.assertIsNone(self.scene.pending)
        self.assertNotIn(marker, str(StageRejected("build", marker)))
        self.assertFalse(self.robot.calls)

    def test_graph_node_error_categories(self):
        for node, code in (("{xyz:[1,2]}", "xyz"), ("{unknown:42}", "transform")):
            with fixture_engine("function build(){return {nodes:{part:" + node + "}}}", "graph") as vm:
                self.assertEqual(stage_reply(vm, "build", []), ["rejected", code])

    def test_js_transport_requires_isolation_and_correct_receipt(self):
        if sys.platform != "linux":
            with self.assertRaises(RuntimeError), javascript(BUILD, "scene"):
                self.fail("unsupported platform")
        with patch("jsrua.runtime.javascript.sys.platform", "linux"), \
                patch("jsrua.runtime.javascript.subprocess.Popen"), \
                patch("jsrua.runtime.javascript.transfer", return_value=["compiled","bad","scene"]):
            with self.assertRaisesRegex(RuntimeError,"receipt"), javascript(BUILD, "scene"):
                self.fail("bad receipt")
