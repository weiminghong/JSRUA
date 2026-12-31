import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from jsrua.backends.pyrua.program import capabilities
from jsrua.runtime.program import dispatch, execute
from jsrua.backends.pyrua import contract
from tests.isolation.mcp_probe import HistoryProbe, scene_probe


class Boundary(unittest.TestCase):
    def test_pinned_guide(self):
        import hashlib
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "guides" / "GUIDE_RPENT.md"
            path.parent.mkdir()
            with self.assertRaises(ValueError):
                contract.read_guide(root)
            path.write_bytes(b"fixture")
            with patch.object(contract, "GUIDE_SHA256", hashlib.sha256(b"fixture").hexdigest()):
                self.assertEqual(contract.read_guide(root), "fixture")
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    contract.read_guide(root)
                if sys.platform == "linux":
                    other = Path(root) / "other"
                    other.write_bytes(b"fixture")
                    path.unlink()
                    path.symlink_to(other)
                    with self.assertRaises(ValueError):
                        contract.read_guide(root)

    def test_history_detector_positive_controls(self):
        import base64
        with tempfile.TemporaryDirectory() as root:
            probe = HistoryProbe(Path(root))
            encoded = base64.b64encode(probe.marker.encode()).decode()
            for packet in ({"error": probe.marker}, {"content": [{"type":"image","data":encoded}]}):
                with self.assertRaises(AssertionError):
                    probe.check(packet)

    def test_camera_is_not_a_path(self):
        robot = type("Robot", (), {"image": lambda self, camera: camera})()
        image = capabilities(robot)["robot.image"]
        self.assertEqual(image("head"), "head")
        with self.assertRaises(ValueError):
            image("../history")

    def test_closed_dispatch(self):
        for key in ["__class__", "robot.artifact", "scene._m", "run_program", "shell"]:
            with self.assertRaises(ValueError):
                dispatch({}, [key, [], {}])

    def test_no_builder_or_implicit_fallback(self):
        robot = type("Robot", (), {"scene": object()})()
        with self.assertRaises(ValueError):
            capabilities(robot)
        for key in ("scene.program", "scene.compile", "builder.object"):
            with self.assertRaises(ValueError):
                dispatch(capabilities(object()), [key, [], {}])


@unittest.skipUnless(sys.platform == "linux", "Linux seccomp required")
class Worker(unittest.TestCase):
    def test_receipt_mismatch_stops_before_callback(self):
        seen = []
        for receipt in (None, ["compiled", "wrong"]):
            with patch("jsrua.runtime.program.transfer", return_value=receipt):
                with self.assertRaisesRegex(RuntimeError, "receipt"):
                    execute("def run(robo): robo.state()", {"robot.state": lambda: seen.append(1)},
                            on_compiled=seen.append)
        self.assertEqual(seen, [])

    def test_receipt_precedes_callbacks(self):
        events = []
        source = "def run(robo): robo.state()"
        execute(source, {"robot.state": lambda: events.append("state")},
                on_compiled=events.append)
        self.assertEqual(events, [source.encode(), "state"])
        with self.assertRaises(RuntimeError):
            execute("def broken(", {}, on_compiled=events.append)
        self.assertEqual(len(events), 2)

    def test_scene_program(self):
        from jsrua.scene.live import LiveScene
        from tests.unit.test_live import Robot, BUILD, WINDOWS, POLICY
        robot = Robot()
        robot.scene = LiveScene(robot, lambda event: None)
        message = execute("def run(robo):\n" + scene_probe("program"), capabilities(robot))
        self.assertIn("scene program checked", message)
        self.assertEqual(robot.calls, [])
        source = f"""def run(robo):
    s = robo.scene
    s.reconstruct({BUILD!r}, {WINDOWS!r}, {POLICY!r})
    print(s.components()['nodes']['end']['parent'])
    s.perform(s.propose()['ticket'])
    print(s.components()['step'])
"""
        self.assertEqual(execute(source, capabilities(robot)).strip(), "bar\n1")
        self.assertEqual(len(robot.calls), 1)

    def test_reference_comparison_stops_in_both_workers(self):
        from jsrua.scene.live import LiveScene
        from tests.unit.test_live import Robot, BUILD, GRAPH, WINDOWS, COMPARE
        for mode, source in (("program", BUILD), ("graph", GRAPH)):
            with self.subTest(mode=mode):
                robot = Robot()
                robot.scene = LiveScene(robot, lambda event: None, mode)
                code = f"""def run(robo):
    s = robo.scene
    s.reconstruct({source!r}, {WINDOWS!r}, {COMPARE!r})
    s.perform(s.propose()['ticket'])
    offer = s.propose()
    assert 'ticket' not in offer
    print(offer['abstain'])
"""
                self.assertEqual(execute(code, capabilities(robot)).strip(), "no_predicted_gain")
                self.assertEqual(len(robot.calls), 1)

    def test_current_episode(self):
        code = """def run(robo):
    print(robo.state().left.eef_pos)
    print(robo.scene.where('item'))
"""
        api = {"robot.state": lambda: {"left": {"eef_pos": [1, 2, 3]}},
               "scene.where": lambda name: name}
        self.assertEqual(execute(code, api), "[1, 2, 3]\nitem\n")

    def test_paths_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / "history"
            history.write_text("private")
            link = Path(tmp) / "other_task"
            link.symlink_to(history)
            paths = [str(history), str(link), str(Path(__file__).resolve()),
                     "/proc/self/environ", "../history", "/etc/passwd"]
            with patch.dict(os.environ, {"TEST_CANARY": "private"}):
                source = f"""def run(robo):
    import os
    assert 'TEST_CANARY' not in os.environ
    for p in {paths!r}:
        try:
            open(p)
        except PermissionError:
            continue
        raise ValueError('unexpected file access')
    print('blocked')
"""
                self.assertEqual(execute(source, {}), "blocked\n")

    def test_no_host_feedback_or_other_tools(self):
        def deny():
            raise RuntimeError("host private history")
        source = """def run(robo):
    for f in (robo.state, robo.artifact, robo.scene.history):
        try:
            f()
        except Exception as e:
            print(e)
"""
        self.assertEqual(execute(source, {"robot.state": deny}), "request denied\n" * 3)

    def test_no_state_carryover(self):
        execute("def run(robo): globals()['memo'] = 4", {})
        self.assertEqual(execute("def run(robo): print('memo' in globals())", {}), "False\n")

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            execute("def run(robo):\n    while True: pass", {}, timeout=.4)
