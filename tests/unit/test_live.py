"""Only fixed, trusted fixtures run in-process. Production has no such switch."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from jsrua.backends.pyrua.program import capabilities
from jsrua.planning.choice import ReviewRule, readout_effect
from jsrua.perception.windows import separating_sites
from jsrua.runtime.javascript import javascript
from jsrua.runtime.receipts import audit_scene_actions
from jsrua.runtime.js_worker import Engine, bootstrap
from jsrua.scene.live import LiveScene


WINDOWS = {"view": ["head", 1, 1, 3, 3]}
# An arbitrary track in an artificial 5x5 image, no task labels or simulator state.
BUILD = """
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
    const delta = pos ? pos.x - (memory.x ?? 0) : null
    return {root, memory:{x:pos?.x ?? null}, readout:{delta}}
}
"""
GRAPH = """
function build(frame, memory, nodes) {
    const view = frame.crops.view
    const col = view.rgb[1].findIndex(p => p[0] > 100)
    const pos = unproject(view, 1, col)
    const matrix = new THREE.Matrix4().setPosition(pos).toArray()
    nodes.bar = {parent:null, site:false, matrix, bounds:null}
    const b = Math.fround(.01)
    nodes.end = {parent:'bar', site:true, matrix, bounds:[[-b,-b,-b],[b,b,b]]}
    return {nodes, memory:{x:pos.x}, readout:{delta:pos.x-(memory.x ?? 0)}}
}
"""
POLICY = """
function propose(h) {
    const y = h.records.at(-1).state.nodes.end.matrix[13]
    return [-.01, .01].map(x => ({action:'move_to',arm:'left',xyz:[x,y,.8],substeps:3}))
}
function predict(h,a) {
    return {delta:h.measurements.at(-1).delta - a.xyz[0]}
}
function value(h,p) { return -Math.abs(p.delta) }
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

    def test_freeze_measurement_preserves_candidates_and_does_not_move(self):
        self.build()
        self.scene.perform(self.scene.propose()["ticket"])
        self.scene.propose()
        _, recorded = self.scene.pending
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
            alt.position.z += .04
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
                    kwargs=dict(arm="left", xyz=[-.01,0,.8], substeps=3))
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
        self.assertEqual(self.robot.calls, [[-.01,0,.8]])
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
        policy = POLICY.replace("action:'move_to',arm:'left',xyz:[x,y,.8],substeps:3",
                                 "action:'set_gripper',arm:'left',val:x>0?1:0,steps:3")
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
        for request in (lambda:self.scene.perform(offer["ticket"]), self.scene.propose, self.build):
            with self.assertRaises(ValueError):
                request()
        self.assertEqual(len(self.robot.calls),1)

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

    def test_js_transport_requires_isolation_and_correct_receipt(self):
        if sys.platform != "linux":
            with self.assertRaises(RuntimeError), javascript(BUILD, "scene"):
                self.fail("unsupported platform")
        with patch("jsrua.runtime.javascript.sys.platform", "linux"), \
                patch("jsrua.runtime.javascript.subprocess.Popen"), \
                patch("jsrua.runtime.javascript.transfer", return_value=["compiled","bad","scene"]):
            with self.assertRaisesRegex(RuntimeError,"receipt"), javascript(BUILD, "scene"):
                self.fail("bad receipt")
