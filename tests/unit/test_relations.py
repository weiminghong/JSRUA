"""Synthetic, task-independent checks for the live JS relation path."""
import ast
import json
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from jsrua.planning.relations import resolve, NeedObservation
from jsrua.planning.choice import readout_effect
from jsrua.runtime.contrast import scene_effect
from jsrua.runtime.feedback import endpoint_history, repeated_move
from jsrua.runtime.receipts import audit_scene_actions
from jsrua.scene.live import LiveScene
from tests.isolation.mcp_probe import scene_probe
from tests.unit.test_live import Robot, WINDOWS, fixture_engine, BUILD, GRAPH, POLICY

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


class OffsetRobot(Robot):
    """Translation bias only. No camera or contact response is simulated."""
    def __init__(self, biases):
        super().__init__()
        self.biases = biases

    def state(self):
        result = super().state()
        if self.calls:
            hand = result.arm("left")
            hand.eef_pos = (np.array(self.calls[-1]) + [self.biases[self.step-1],0,0]).tolist()
            hand.tcp_pos = (np.array(hand.eef_pos) - [0,0,.12]).tolist()
        return result


class Relations(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.robot = Robot()
        self.scene = LiveScene(self.robot, self.log.append)
        p = patch("jsrua.scene.live.javascript", fixture_engine)
        p.start()
        self.addCleanup(p.stop)
        self.enterContext(patch("jsrua.runtime.contrast.javascript", fixture_engine))

    def test_surface_frame_is_a_metric_image_fit(self):
        source = """
        function observe(input) {
            return surfaceFrame(input.crop, 4, 6, input.normal, .001)
        }
        function build() {}
        """
        with fixture_engine(source, "scene") as run:
            def fit(depth, normal=(0,0,1)):
                crop = dict(rc=[11,17], K=[[100,0,23],[0,200,15],[0,0,1]],
                            E=[[0,-1,0,.1],[1,0,0,-.2],[0,0,1,.3]], depth=depth.tolist())
                return run("observe", dict(crop=crop, normal=normal))
            z = np.full((9,13), 1.2)
            z[2:7,2:11] = 1.
            z[0,:] = 1.  # disconnected, same plane
            result = fit(z)
            self.assertEqual(result["count"],45)
            self.assertFalse(result["clipped"])
            np.testing.assert_allclose(result["center"], [.2,.1,.7])
            np.testing.assert_allclose(result["spans"], [.02,.08])
            np.testing.assert_allclose(np.abs(result["shortAxis"]),[1,0,0],atol=1e-8)
            self.assertTrue(fit(np.ones_like(z))["clipped"])
            self.assertIsNone(fit(z, [0,0,0]))
            self.assertIsNone(fit(z, [1,0,0]))
            z[4,6] = 0.
            self.assertIsNone(fit(z))
            z[:,:] = 1.2
            z[4,:] = 1.
            self.assertIsNone(fit(z))
            # z_camera + x_camera = 1, world normal (0,-1,1).
            tilted = 1/(1+(np.arange(13)-6)/100)
            result = fit(np.tile(tilted,(9,1)), [0,-1,1])
            self.assertEqual(result["count"],117)
            self.assertAlmostEqual(np.dot(result["longAxis"],[0,-1,1]),0)

    def test_patch_relocation_changes_control_equally_in_both_modes(self):
        source = """
        function observe(crops) {
            const f=surfaceFrame(crops.view,2,2,[0,0,1],.002)
            return {x:f.center[0]}
        }
        function build(frame) {
            const root=new THREE.Group()
            root.name='target'
            root.position.set(frame.effects.x,0,.8)
            return {GEOMETRY,readout:frame.effects}
        }"""
        policy = """function propose() {
            return {action:'move_to',arm:'left',node:'target',tip:'eef',substeps:3}
        }"""
        for mode, geometry in (("program","root"),("graph","nodes:{target:root.position.toArray()}")):
            robot=Robot()
            scene=LiveScene(robot, self.log.append, mode)
            def depth(camera, *, step):
                z=np.full((5,5),1.2)
                z[1:4,1+step:3+step]=1.
                return z
            robot.depth=depth
            scene.reconstruct(source.replace("GEOMETRY",geometry), {"view":["head",0,0,5,5]}, policy)
            first=scene.propose()
            self.assertAlmostEqual(first["nominal"]["xyz"][0],-.005)
            scene.perform(first["ticket"])
            second=scene.propose()
            self.assertAlmostEqual(second["nominal"]["xyz"][0],.005)
            self.assertIn("xyz",second["observation_effect"]["command_fields"])

    def test_same_bias_cancels_and_a_reversal_can_double_the_miss(self):
        for mode, source in (("program", BUILD), ("graph", GRAPH)):
            for bias in (.003, -.003):
                with self.subTest(mode=mode, bias=bias):
                    robot, events = OffsetRobot([.003, bias]), []
                    scene = LiveScene(robot, events.append, mode)
                    scene.reconstruct(source, WINDOWS, FOLLOW)
                    first = scene.propose()
                    self.assertEqual(first["nominal"], first["candidates"][0])
                    scene.perform(first["ticket"])
                    second = scene.propose()
                    goal = second["nominal"]["xyz"]
                    self.assertAlmostEqual(second["candidates"][0]["xyz"][0], goal[0]-.003)
                    scene.perform(second["ticket"])
                    self.assertAlmostEqual(robot.state().arm("left").eef_pos[0]-goal[0], bias-.003)
                    ledger = [dict(stateful=True, ok=True, env_steps=3, tool="move_to",
                                   kwargs=dict(xyz=x, arm="left", substeps=3)) for x in robot.calls]
                    self.assertEqual(len(audit_scene_actions(events, ledger)), 2)
                    altered = deepcopy(ledger)
                    altered[0]["summary"] = dict(final_eef_xyz=robot.calls[0])
                    with self.assertRaisesRegex(ValueError, "native measurement"):
                        audit_scene_actions(events, altered)
                    for op in ("js_build", "js_dispatch", "js_decision"):
                        corrupt = deepcopy(events)
                        record = next(e for e in corrupt if e["op"] == op and e["step"] == 1)
                        if op == "js_build":
                            record["record"]["state"]["endpoints"] = {}
                        else:
                            record["nominal"] = first["nominal"]
                        with self.assertRaises(ValueError):
                            audit_scene_actions(corrupt, ledger)
                    self.assertEqual(scene.reconstruct(source+" ", WINDOWS, FOLLOW)["endpoints"], {})

    def test_correction_is_bounded_and_local_to_the_active_arm(self):
        state = self.scene.reconstruct(BUILD, WINDOWS, FOLLOW)
        sample = dict(step=1, delta_m=[.004,0,0], remaining_m=[.008,0,0])
        intent = dict(action="move_to", arm="left", node="end", substeps=3, limit_m=.01)
        start = np.array(state["arms"]["left"]["eef_pos"])
        base = resolve(intent,state)
        state["endpoints"] = {"right":sample}
        self.assertEqual(resolve(intent,state), base)
        state["endpoints"] = {"left":sample}
        target = np.array(resolve(intent,state)["xyz"])
        self.assertLessEqual(np.linalg.norm(target-start), .010000001)
        self.assertLessEqual(np.linalg.norm(target-base["xyz"]), .004000001)
        self.assertGreater(target[0], base["xyz"][0])
        self.assertEqual(resolve(intent,state,compensate=False), base)
        self.assertTrue(repeated_move([(base,base), (dict(base,substeps=4),base)],
                                      dict(base,substeps=5),base))
        tr = dict(step=2,action=dict(arm="left",action="set_gripper"))
        self.assertEqual(endpoint_history(state["endpoints"],tr), {})
        tr["action"]["arm"] = "right"
        self.assertEqual(endpoint_history(state["endpoints"],tr),state["endpoints"])
        self.assertEqual(endpoint_history(state["endpoints"],dict(tr,step=4)), {})

    def _pair(self, policy=FOLLOW, mode="program", source=None):
        robot, events = Robot(), []
        scene = LiveScene(robot, events.append, mode)
        scene.reconstruct(source or (GRAPH if mode == "graph" else BUILD), WINDOWS, policy)
        for _ in range(2):
            vote = scene.propose()
            scene.perform(vote["ticket"])
        ledger = [dict(stateful=True, ok=True, env_steps=3, tool="move_to",
                       kwargs=dict(xyz=x, arm="left", substeps=3)) for x in robot.calls]
        return json.loads(json.dumps(events)), ledger

    def test_single_proposal_has_no_rank_but_target_moves(self):
        self.scene.reconstruct(BUILD, WINDOWS, FOLLOW)
        self.scene.perform(self.scene.propose()["ticket"])
        self.scene.propose()
        with fixture_engine(FOLLOW, "policy") as evaluate:
            rank = readout_effect(self.scene.history, self.scene.pending[1], evaluate)
        self.assertIsNone(rank["changed"])
        self.assertEqual(rank["reason"], "no_comparison")
        results = []
        for mode in ("program", "graph"):
            events, ledger = self._pair(FOLLOW, mode)
            original = deepcopy(events)
            effect = scene_effect(events, ledger, 2, FOLLOW)
            self.assertEqual(events, original)
            self.assertIsNone(effect["ranking_changed"])
            self.assertTrue(effect["command_changed"])
            self.assertFalse(effect["menu_changed"])
            self.assertEqual(effect["fixed_intent_action"], effect["held_action"])
            self.assertAlmostEqual(effect["action"]["xyz"][0]-effect["held_action"]["xyz"][0], -.02)
            results.append(effect)
        self.assertEqual(*results)

    def test_reproposal_can_cancel_a_changed_binding(self):
        policy = FOLLOW.replace("substeps:3",
            "offset:[-h.records.at(-1).state.nodes.end.matrix[12],0,0],substeps:3")
        events, ledger = self._pair(policy)
        effect = scene_effect(events, ledger, 2, policy)
        self.assertNotEqual(effect["action"], effect["fixed_intent_action"])
        self.assertTrue(effect["menu_changed"])
        self.assertFalse(effect["command_changed"])
        live = next(e["observation_effect"] for e in events
                    if e["op"] == "js_decision" and e["attempt"] == 2)
        self.assertTrue(live["nodes_changed"])
        self.assertEqual(live["command_fields"], [])

    def test_preflight_reads_no_new_sensor_and_only_commits_current_memory(self):
        for mode, source in (("graph", GRAPH), ("program", BUILD)):
            robot, events = Robot(), []
            scene = LiveScene(robot, events.append, mode)
            scene.reconstruct(source, WINDOWS, FOLLOW)
            offer = scene.propose()
            self.assertIsNone(offer["observation_effect"])
            scene.perform(offer["ticket"])
            saved = deepcopy((scene.memory, scene.history, scene.nodes, scene.windows))
            with patch.object(robot, "image", side_effect=AssertionError), \
                    patch.object(robot, "depth", side_effect=AssertionError):
                vote = scene.propose()
            effect = vote["observation_effect"]
            self.assertEqual(effect["step"], 1)
            self.assertEqual(effect["status"], "compared")
            self.assertEqual(effect["changed_effects"], ["delta"])
            self.assertEqual(effect["command_fields"], ["xyz"])
            self.assertAlmostEqual(effect["delta_m"][0], -.02)
            self.assertEqual((scene.memory, scene.history, scene.nodes, scene.windows), saved)
            self.assertEqual(scene.queries, 0)
            self.assertEqual(len(robot.calls), 1)
            self.assertEqual(sum(e["op"] == "js_build" for e in events), 2)
            scene.perform(vote["ticket"])
            self.assertAlmostEqual(robot.calls[-1][0], -.01)
            self.assertEqual(scene.summary()["observation_effect"], effect)

    def test_old_view_request_cannot_reframe_or_take_the_ticket(self):
        policy = FOLLOW.replace("return {", """
            if (h.records.at(-1).idx && h.effects.at(-1).delta > 0)
                return {look:{v:["head",0,0,1,1]}}
            return {""")
        self.scene.reconstruct(BUILD, WINDOWS, policy)
        self.scene.perform(self.scene.propose()["ticket"])
        vote = self.scene.propose()
        self.assertEqual(vote["observation_effect"]["prior_stop"], "look_requested")
        self.assertIsNone(vote["observation_effect"]["command_fields"])
        self.assertEqual(self.scene.windows, WINDOWS)
        self.assertEqual(self.scene.queries, 0)
        self.scene.perform(vote["ticket"])
        self.assertEqual(len(self.robot.calls), 2)

    def test_previous_view_failure_is_not_reported_as_a_static_command(self):
        code = BUILD.replace("const root =", """
            if (frame.step && frame.effects.delta>0) return {root:new THREE.Group(),readout:{}}
            const root =""")
        self.scene.reconstruct(code, WINDOWS, FOLLOW)
        self.scene.perform(self.scene.propose()["ticket"])
        offer = self.scene.propose()
        self.assertEqual(offer["observation_effect"], {"status":"unavailable","step":1})
        self.assertIsNone(self.scene.stage)
        self.assertIn("ticket", offer)
        self.scene.reconstruct(code + " ", WINDOWS, FOLLOW)
        self.assertIsNone(self.scene.propose()["observation_effect"])

    def test_transition_change_recomputed_without_replaying_motion(self):
        policy = FOLLOW.replace("return {", """
            const t = h.records.at(-1).state.last_transition
            if (t && t.change.delta === 0) return {look:{v:["head",0,0,1,1]}}
            return {""")
        events, ledger = self._pair(policy)
        effect = scene_effect(events, ledger, 2, policy)
        self.assertEqual(effect["held_stop"], "look_requested")
        self.assertTrue(effect["permission_changed"])
        self.assertIsNone(effect["command_changed"])
        self.assertIsNone(effect["held_action"])

    def test_same_command_menu_can_change_rank(self):
        # Vary only the readout. Avoid rounding shifts from moving the origin.
        source = BUILD.replace("root.add(site)", "root.position.set(0,0,1);root.add(site)")
        events, ledger = self._pair(POLICY, source=source)
        effect = scene_effect(events, ledger, 2, POLICY)
        self.assertTrue(effect["ranking_changed"])
        self.assertTrue(effect["command_changed"])

    def test_changed_menu_does_not_count_as_rank_reversal(self):
        policy = POLICY.replace("x-dx", "x")
        events, ledger = self._pair(policy)
        effect = scene_effect(events, ledger, 2, policy)
        self.assertIsNone(effect["ranking_changed"])

    def test_scene_contrast_requires_verified_prefix(self):
        events, ledger = self._pair()
        with self.assertRaisesRegex(ValueError, "earlier observation"):
            scene_effect(events, ledger, 1, FOLLOW)
        with self.assertRaisesRegex(ValueError, "matching sources"):
            scene_effect(events, ledger, 2, FOLLOW + " ")
        with self.assertRaisesRegex(ValueError, "native command"):
            scene_effect(events, ledger[:-1], 2, FOLLOW)
        # Preserve the resolved command but change the recorded intent.
        row = next(e for e in events if e["op"] == "js_decision" and e["attempt"] == 2)
        row["intents"][0]["offset"] = [0,0,0]
        with self.assertRaisesRegex(ValueError, "reproduce factual"):
            scene_effect(events, ledger, 2, FOLLOW)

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
