import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from jsrua.backends.pyrua.program import capabilities
from jsrua.runtime.program import dispatch, execute
from jsrua.scene.program import Program


class Boundary(unittest.TestCase):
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

    def test_builder(self):
        class Fake:
            def program(self):
                return Program(1, 1)

            def compile(self, p):
                return list(p.nodes)
        robot = type("Robot", (), {"scene": Fake()})()
        api = capabilities(robot)
        key = api["scene.program"]()
        api["builder.object"](key, "item", views={"head": [1, 2]})
        self.assertEqual(api["scene.compile"](key), ["item"])
        with self.assertRaises(KeyError):
            api["scene.compile"](key)


@unittest.skipUnless(sys.platform == "linux", "Linux seccomp required")
class Worker(unittest.TestCase):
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
        class Scene:
            def program(self):
                return Program(1, 1)

            def compile(self, p):
                return list(p.nodes)
        robot = type("Robot", (), {"scene": Scene()})()
        source = """def run(robo):
    p = robo.scene.program()
    p.object('part', views={'head': [2, 3]})
    print(robo.scene.compile(p))
"""
        self.assertEqual(execute(source, capabilities(robot)).strip(), "['part']")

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
