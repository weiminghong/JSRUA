import unittest
from types import SimpleNamespace

from jsrua.backends.pyrua.program import dispatch_choice
from jsrua.planning.choice import context, decide
from jsrua.runtime.feedback import History


def opening(x):
    return dict(action="set_gripper", arm="left", val=x, steps=4)


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.h = History((dict(x=0, y=1), dict(x=1, y=1)),
                         (dict(idx=2, state={}, action=None),
                          dict(idx=3, state={}, action=opening(.3))))

    @staticmethod
    def model(stage, state, *args):
        if stage == "propose":
            return [opening(0), opening(1)]
        if stage == "predict":
            return dict(x=args[0]["val"] * 2, y=1 - args[0]["val"])
        if stage == "value":
            assert len(args) == 1 and set(args[0]) == {"x", "y"}
            return args[0]["x"] + args[0]["y"]
        raise AssertionError

    def test_same_information_and_strict_reversal(self):
        graph = context(self.h, "graph")
        self.assertEqual(graph["nodes"]["x"], {"2": 0, "3": 1})
        self.assertEqual(graph["edges"], [(2, 3, opening(.3))])
        d = decide(self.h, "program", self.model)
        self.assertEqual(d, decide(self.h, "graph", self.model))
        self.assertEqual(d.action, opening(1))
        self.assertFalse(d.tied)
        self.assertEqual(d.without["x"]["selected"], 0)
        self.assertFalse(d.without["x"]["tied"])
        self.assertEqual(d.without["y"]["selected"], 1)

    def test_effect_of_tie_is_visible(self):
        def policy(stage, *args):
            return 0 if stage == "value" else self.model(stage, *args)
        d = decide(self.h, "program", policy)
        self.assertTrue(d.tied)
        self.assertEqual(d.selected, 0)

    def test_equal_predictions_share_utility_and_cache_expires(self):
        calls = []
        def policy(stage, *args):
            if stage == "predict":
                return {"x": 2}
            if stage == "value":
                calls.append(True)
                return len(calls)
            return self.model(stage, *args)
        for i in (1, 2):
            d = decide(self.h, "program", policy)
            self.assertEqual(d.scores, (i, i))
            self.assertTrue(d.tied)

    def test_bad_choices_fail_before_motion(self):
        for stage, result in [
            ("propose", [opening(0)]), ("propose", [opening(0), opening(0)]),
            ("propose", [opening(0), opening(2)]),
            ("propose", [opening(0), dict(opening(1), private=1)]),
            ("propose", [opening(0), dict(arm="right", action="move_to",
                                         xyz=[0, 0, 0], quat=[0]*4, substeps=3)]),
            ("predict", {"not_measured": 0}), ("predict", {"x": float("nan")}),
            ("value", float("inf"))]:
            def invalid(name, *args):
                return result if name == stage else self.model(name, *args)
            with self.assertRaises(ValueError):
                decide(self.h, "program", invalid)

    def test_only_one_selected_command_and_no_stale_execution(self):
        state = SimpleNamespace(terminated=False, truncated=False, step=3)
        calls = []
        def commit(**kwargs):
            calls.append(kwargs)
            state.step += 1
        robo = SimpleNamespace(set_gripper=commit, move_to=None, state=lambda: state)
        d = decide(self.h, "graph", self.model)
        self.assertFalse(calls)
        dispatch_choice(robo, d)
        with self.assertRaises(ValueError):
            dispatch_choice(robo, d)
        self.assertEqual(calls, [dict(arm="left", val=1, steps=4)])
