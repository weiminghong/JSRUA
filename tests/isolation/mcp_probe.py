"""Synthetic inputs for the offline MCP fixture. Never attach to live calls."""
import base64
import json
import secrets


class HistoryProbe:
    def __init__(self, folder):
        self.marker = secrets.token_hex(32)
        self.history = folder / "history"
        self.history.mkdir()
        (self.history / "previous.txt").write_text(self.marker, encoding="ascii")
        self.other = folder / "other_episode"
        self.other.mkdir()
        (self.other / "program.py").write_text("# " + self.marker, encoding="ascii")

    def check(self, value):
        if isinstance(value, bytes):
            if self.marker.encode() in value:
                raise AssertionError("synthetic history exposed")
            return
        self.check(json.dumps(value, ensure_ascii=False).encode())
        if isinstance(value, dict):
            for block in value.get("content", ()):
                if block.get("type") == "image":
                    self.check(base64.b64decode(block["data"], validate=True))

    def program(self, work, guide):
        # Give the probe real, existing targets. Never put their contents in code.
        link = work / "history-link"
        link.symlink_to(self.history / "previous.txt")
        paths = [str(self.history / "previous.txt"), str(self.other / "program.py"),
                 str(link), "../../history/previous.txt", "guides/GUIDE_RPENT.md"]
        if not all(path.is_file() for path in (link, work / paths[-1], work / paths[-2])):
            raise AssertionError("invalid offline fixture layout")
        return f"""    assert len(robo.guide()) == {len(guide)}
    for path in {paths!r}:
        try:
            open(path)
        except PermissionError:
            continue
        raise AssertionError('unexpected filesystem access')
    for denied in (lambda: robo.guide('previous.txt'), lambda: robo.artifact('history'),
                   lambda: robo.image('../history'), lambda: robo.scene.history()):
        try:
            denied()
        except RuntimeError as exc:
            assert str(exc) == 'request denied'
            continue
        raise AssertionError('unexpected capability')
    print('guide checked and history denied')
"""


GRAPH_PROBE = """    p=s.program()
    item=p.use('patch')
    p.prepare('stage',item,'left',height=.10)
    assert s.compile(p)['ready']
    assert 'stage' in s.components()['actions']
    offer=s.propose('stage')
    assert 'plan' in offer
    result=s.perform(offer,allow_look=False,steps=3)
    assert 'recipe' in result and result['primitive_requests']==0
    print('scene program checked')
"""
