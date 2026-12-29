"""Check the upstream path sampler and PyRUA ledger without any simulator or model."""
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from jsrua.runtime.receipts import audit_scene_actions
from jsrua.scene.live import LiveScene
from tests.integration.test_live_tool import Backend
from tests.unit.test_live import BUILD, POLICY, WINDOWS, fixture_engine


def primitives_type():
    """Load the unmodified RPent primitive implementation from a trusted checkout.
    On Windows its package init imports fcntl. Only the unused clients are stubbed.
    """
    if sys.platform == "linux":
        from robots.robotwin.primitives import RoboTwinPrimitives
        return RoboTwinPrimitives
    path = Path(os.environ["RPENT_ROOT"]) / "robots/robotwin/primitives.py"
    spec = importlib.util.spec_from_file_location("offline_primitives", path)
    module = importlib.util.module_from_spec(spec)
    imports = {
        "robots.robotwin.env_client": SimpleNamespace(RoboTwinEnvClient=None),
        "robots.robotwin.vla_client": SimpleNamespace(LingBotVLAClient=None),
        "robots.robotwin.robot_spec": SimpleNamespace(MODEL_SPEC=None, ROBOTWIN_CAMERA_NAMES=()),
    }
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(module)
    return module.RoboTwinPrimitives


class PathFixture:
    """Known finite joint path. No dynamics or ground-truth task outcome."""
    def __init__(self, length, interrupt):
        self.length, self.interrupt = length, interrupt
        self.terminated = self.truncated = False
        self.samples = []
        self.last_info = {"robot_state": dict(left_eef_pose=[0,0,.8,1,0,0,0],
                                              qpos_target14=[0.]*14, left_gripper=1.)}

    def plan_arm_path(self, arm, target):
        self.target = target.tolist()
        return dict(status="Success", position=np.arange(self.length*6).reshape(-1,6))

    def step(self, action, *, action_type):
        assert action_type == "qpos" and action.shape == (14,)
        self.samples.append(action.tolist())
        self.truncated = len(self.samples) == self.interrupt
        self.last_info["robot_state"].update(qpos_target14=self.samples[-1], left_eef_pose=self.target)
        status = dict(take_action_cnt=len(self.samples), step_lim=100)
        return {}, 0, False, self.truncated, dict(executed_actions=1, episode_status=status)


class NativeBackend(Backend):
    def __init__(self, length, interrupt=None):
        super().__init__()
        self.env = PathFixture(length, interrupt)
        self.prim = primitives_type()(env=self.env, model=None, seed=0, check_cancelled=lambda: None)

    def env_steps(self):
        return self.prim.native_actions

    def execute_tool(self, name, args):
        envelope = {}
        if name == "move_to":
            envelope["log"] = dict(result=self.prim.move_to(**args))
            self.sensor.step += 1
        elif name != "view_env_state":
            raise AssertionError("unexpected primitive")
        status = dict(take_action_cnt=len(self.env.samples), step_lim=100)
        return dict(**envelope, step=self.sensor.step, truncated=self.env.truncated,
                    state=dict(**self.env.last_info, episode_status=status))


@unittest.skipUnless(os.environ.get("RPENT_ROOT") and importlib.util.find_spec("pyrualean"),
                     "requires RPENT_ROOT and PyRUA-Lean")
class NativePath(unittest.TestCase):
    def check_path(self, length, expected, interrupt=None):
        from pyrualean.robotwin import RobotwinRobot
        backend = NativeBackend(length, interrupt)
        robot = RobotwinRobot(backend, primitives="no-vla")
        log = []
        scene = LiveScene(robot, log.append)
        transport = (nullcontext() if sys.platform == "linux" else
                     patch("jsrua.scene.live.javascript", fixture_engine))
        with transport:
            scene.reconstruct(BUILD, WINDOWS, POLICY)
            event = scene.perform(scene.propose()["ticket"])
        self.assertEqual([q[0] for q in backend.env.samples], expected)
        ledger = [row.to_dict() for row in robot._ledger.records]
        audit, = audit_scene_actions(log, ledger)
        self.assertEqual(audit["planned"], min(length, 3))
        self.assertEqual(audit["executed"], len(expected))
        self.assertEqual(audit["complete"], interrupt is None)
        self.assertEqual(event["scene"]["status"], "ready" if interrupt is None else "inspect_receipt")

    def test_short_native_plan(self):
        self.check_path(2, [0,6])

    def test_downsample_long_plan(self):
        self.check_path(7, [0,18,36])

    def test_interruption_does_not_refresh(self):
        self.check_path(7, [0,18], interrupt=2)
