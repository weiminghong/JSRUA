"""Synthetic, task-independent checks for the live JS relation path."""
import ast
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from jsrua.planning.relations import resolve, NeedObservation
from jsrua.runtime.receipts import audit_scene_actions
from jsrua.scene.live import LiveScene
from tests.isolation.mcp_probe import scene_probe
from tests.unit.test_live import Robot, WINDOWS, fixture_engine, BUILD, GRAPH

FOLLOW = """function propose(h) {
    return {action:"move_to",arm:"left",node:"end",substeps:3}
}"""
TRACK = """
function observe(crops) {
    const a=trackPixels(crops.view, rgb=>rgb[0]>100)
    return {effects:{u:a.col},pixels:{u:["view","col"]},clipped:a.clipped?["u"]:[]}
}
function build(frame) {
    const root = new THREE.Group()
    root.name = 'end'
    const v=frame.crops.view, col=frame.effects.u-v.rc[1]
    root.position.copy(unproject(v,2-v.rc[0],col))
    if (!projectSite(v,root.position.toArray()).inside) throw Error('bad projection')
    return {root, readout:frame.effects}
}
"""


class Relations(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.robot = Robot()
        self.scene = LiveScene(self.robot, self.log.append)
        p = patch("jsrua.scene.live.javascript", fixture_engine)
        p.start()
        self.addCleanup(p.stop)

    def test_offline_probe_sources(self):
        for mode in ("program", "graph", "snapshot"):
            robot = Robot()
            scene = LiveScene(robot, self.log.append, mode)
            for move in (False, True):
                tree = ast.parse("def run(robo):\n" + scene_probe(mode, move=move))
                source, policy = [ast.literal_eval(n.value) for n in tree.body[0].body[1:3]]
                scene.reconstruct(source, {"crop":["head",0,0,1,1]}, policy)
                d = scene.propose()
                if move:
                    self.assertEqual(d["basis"], "relation")
                    scene.perform(d["ticket"])
                else:
                    self.assertEqual(d["abstain"], "tie")
            self.assertEqual(len(robot.calls), 1)

    def test_child_motion_follows_current_pixels_in_both_modes(self):
        source = BUILD.replace("root.add(site)", "site.position.x=.03;root.add(site)")
        graph = GRAPH.replace("nodes.end = {parent:'bar', site:true, matrix,",
                              "if(!nodes.end)nodes.end = {parent:'bar', site:true, local:[.03,0,0],")
        for mode,code in (("program",source),("graph",graph)):
            with self.subTest(mode=mode):
                robot,events=Robot(),[]
                scene=LiveScene(robot,events.append,mode)
                scene.reconstruct(code,WINDOWS,FOLLOW)
                for _ in range(2):
                    vote=scene.propose()
                    self.assertEqual(vote["basis"],"relation")
                    self.assertEqual(vote["forecasts"], ({},))
                    scene.perform(vote["ticket"])
                np.testing.assert_allclose(robot.calls,[[.04,0,1.12],[.02,0,1.12]])
                self.assertEqual(scene.components()["last_transition"]["action"]["xyz"],robot.calls[1])
                ledger=[dict(stateful=True,ok=True,env_steps=3,tool="move_to",
                             kwargs=dict(xyz=x,arm="left",substeps=3)) for x in robot.calls]
                self.assertEqual(len(audit_scene_actions(events,ledger)),2)
                for key in ("offset","node"):
                    forged=deepcopy(events)
                    next(e for e in forged if e["op"]=="js_decision")["intents"][0][key] = (
                        [.003,0,0] if key=="offset" else "absent")
                    with self.assertRaises(ValueError):
                        audit_scene_actions(forged,ledger)

    def test_empty_selection_means_all_effects_in_both_modes(self):
        policy = FOLLOW.replace("substeps:3", "substeps:3,requires:[]")
        for mode, source in (("program", BUILD), ("graph", GRAPH)):
            for measured, reason in (("{delta:1, other:2}", None),
                                     ("{delta:1, other:null}", "missing"),
                                     ("{effects:{delta:1, other:2}, clipped:['other']}", "clipped")):
                with self.subTest(mode=mode, reason=reason):
                    robot, events = Robot(), []
                    scene = LiveScene(robot, events.append, mode)
                    code = "function observe(){return " + measured + "}\n" + source[source.index("function build"):]
                    scene.reconstruct(code, WINDOWS, policy)
                    vote = scene.propose()
                    if reason:
                        self.assertEqual(vote["abstain"], reason)
                        self.assertNotIn("ticket", vote)
                    else:
                        self.assertIn("ticket", vote)
                        self.assertNotIn("requires", vote["intents"][0])
                        self.assertEqual(vote["candidates"][0],
                                         resolve(vote["intents"][0], scene.components()))
                    self.assertFalse(robot.calls)
                    audit_scene_actions(events, [])

    def test_malformed_selection_and_noncanonical_ledger_still_fail(self):
        for bad in ("null", "false", "0", "''", "[null]", "{}"):
            self.scene.reconstruct(BUILD, WINDOWS, FOLLOW.replace("substeps:3", "substeps:3,requires:" + bad))
            with self.assertRaisesRegex(ValueError, "expected measurement keys"):
                self.scene.propose()
        self.scene.reconstruct(BUILD, WINDOWS, FOLLOW)
        self.scene.propose()
        self.log[-1]["intents"][0]["requires"] = []
        with self.assertRaises(ValueError):
            audit_scene_actions(self.log, [])
        self.assertFalse(self.robot.calls)

    def test_pose_transforms_and_guard(self):
        state=self.scene.reconstruct(BUILD,WINDOWS,FOLLOW)
        move=dict(action="move_to",arm="left",node="end",substeps=3,offset=[.02,0,0])
        state["nodes"]["end"]["matrix"][:8]=[0,1,0,0,-1,0,0,0]
        np.testing.assert_allclose(resolve(move,state)["xyz"],[.01,.02,1.12])
        np.testing.assert_allclose(resolve(dict(move,quat=[0,1,0,0]),state)["xyz"],[.01,.02,.88])
        self.assertAlmostEqual(np.linalg.norm(np.array(resolve(dict(move,limit_m=.01),state)["xyz"])-[0,0,.8]),.01)
        with self.assertRaises(NeedObservation):
            resolve(dict(move,within_m=.001),state)
        self.assertIn("xyz",resolve(dict(move,tolerance_m=.001),state))
        with self.assertRaises(ValueError):
            resolve(dict(move,xyz=[0,0,0]),state)

    def test_reframe_and_clip(self):
        self.scene.reconstruct(TRACK,WINDOWS,FOLLOW)
        self.assertEqual(self.scene.propose()["abstain"], "clipped")
        policy=FOLLOW.replace("return {action", """
        if(h.records.at(-1).state.clipped.length) return {look:{view:["head",0,0,5,5]}}
        return {action""")
        self.scene.reconstruct(TRACK,WINDOWS,policy)
        self.assertEqual(self.scene.propose()["abstain"],"reobserved")
        self.assertEqual(len(self.scene.history.records),1)
        self.assertEqual(self.robot.calls,[])
        self.assertIn("ticket",self.scene.propose())
        self.assertEqual(self.scene.queries,1)
        self.scene.reconstruct(TRACK,WINDOWS,policy)
        self.assertEqual(self.scene.propose()["abstain"],"review_required")
        self.assertEqual(self.scene.queries,1)
        audit_scene_actions(self.log,[])

    def test_outside_prediction_and_empty_recovery_never_move(self):
        wide={"view":["head",0,0,5,5]}
        self.scene.reconstruct(TRACK,wide,FOLLOW+"function predict(){return {u:5}}")
        self.assertEqual(self.scene.propose()["abstain"],"outside_view")
        self.scene.reconstruct(TRACK,wide,"function propose(){return []}")
        self.assertEqual(self.scene.propose()["abstain"],"review_required")
        self.scene.reconstruct(TRACK,wide,FOLLOW.replace('"end"','"gone"'))
        self.assertEqual(self.scene.propose()["abstain"],"missing_node")
        self.assertFalse(self.robot.calls)

    def test_clipped_post_image_is_unscorable(self):
        self.robot.pixels = [2,1,2]
        self.scene.reconstruct(TRACK,WINDOWS,FOLLOW+"function predict(){return {u:2}}")
        self.scene.perform(self.scene.propose()["ticket"])
        completed = self.scene.components()["last_transition"]
        self.assertEqual(completed["observed"], {"u":1})
        self.assertEqual(completed["change"], {"u":None})
        self.assertEqual(completed["error"], {"u":None})
        self.assertEqual(self.scene.propose()["abstain"],"clipped")
        ledger = [dict(stateful=True, ok=True, env_steps=3, tool="move_to",
                       kwargs=dict(arm="left",xyz=self.robot.calls[0],substeps=3))]
        audit_scene_actions(self.log,ledger)
        with self.assertRaisesRegex(ValueError, "missing post-action"):
            audit_scene_actions([e for e in self.log if e.get("step") != 1 or e["op"] == "js_receipt"],ledger)
        refreshed = self.scene.reconstruct(TRACK, {"view":["head",0,0,5,5]}, FOLLOW)
        self.assertFalse(refreshed["clipped"])
        self.assertEqual(refreshed["last_transition"], completed)
        self.assertEqual(refreshed["forecast_error"], {"u":None})
        audit_scene_actions(self.log,ledger)
        forged = deepcopy(self.log)
        forged[-1]["error"] = {"u":-1}
        with self.assertRaisesRegex(ValueError, "altered transition"):
            audit_scene_actions(forged,ledger)
        self.scene.reconstruct(BUILD, WINDOWS, FOLLOW)
        self.assertIsNone(self.scene.components()["last_transition"])

    def test_changing_reference_invalidates_a_ticket(self):
        self.scene.reconstruct(BUILD,WINDOWS,FOLLOW)
        ticket=self.scene.propose()["ticket"]
        self.scene.history.records[-1]["state"]["nodes"]["end"]["matrix"][12]+=.1
        with self.assertRaisesRegex(ValueError,"stale relation"):
            self.scene.perform(ticket)
        self.assertFalse(self.robot.calls)

    def test_local_solver_uses_authored_cost_and_ambiguous_targets_stop(self):
        policy=FOLLOW.replace('node:"end"', '''node:"end",offset:solveLocal([0,0,0],.1,
                     x=>Math.pow(x[1]-.05,2)+x[0]*x[0]+x[2]*x[2]).offset''')
        self.scene.reconstruct(BUILD,WINDOWS,policy)
        self.assertAlmostEqual(self.scene.propose()["candidates"][0]["xyz"][1],.05)
        source=BUILD.replace("return {root,", """
            const alt=root.clone()
            alt.position.z+=.01
            return {root,alternatives:[{root:alt,readout:{delta}}],""")
        self.scene.reconstruct(source,WINDOWS,policy)
        self.assertEqual(self.scene.propose()["abstain"],"ambiguous_target")
        self.assertFalse(self.robot.calls)
