import importlib.util
import sys
import unittest

import numpy as np

from jsrua.backends.pyrua.program import ForecastEvaluator
from jsrua.planning.choice import decide
from jsrua.runtime.feedback import History

POLICY = """
def measure(rgb, xyz, state):
    return {"reading": float(xyz["head"][0,0,0])}
def propose(H):
    return [dict(arm="right",action="set_gripper",val=v,steps=5) for v in (0,1)]
def predict(H, u):
    return {"reading": u["val"]}
def value(H, p):
    return p["reading"]
"""


@unittest.skipUnless(sys.platform == "linux" and importlib.util.find_spec("pyrualean"),
                     "requires the Linux PyRUA runtime")
class ForecastBoundary(unittest.TestCase):
    def test_isolated_ranking_has_no_robot_capability(self):
        log = []
        ev = ForecastEvaluator(POLICY, lambda stage, raw: log.append(stage))
        images = {c: np.zeros((240, 320, 3)) for c in ("head", "left_wrist", "right_wrist")}
        m = ev.measure(images, images, {})
        h = History((m,), (dict(idx=0, action=None, state={}),))
        self.assertEqual(decide(h, "program", ev), decide(h, "graph", ev))
        self.assertEqual(log, ["measure"] + ["propose", "predict", "predict", "value", "value"] * 2)
        with self.assertRaises(ValueError):
            ev("move_to", {})

    def test_attempted_effect_cannot_reach_a_robot(self):
        with self.assertRaises((ValueError, RuntimeError)):
            ev = ForecastEvaluator(POLICY.replace('return p["reading"]',
                                    'return scene.perform({})'), lambda *_: None)
            ev("value", {}, dict(reading=1))
