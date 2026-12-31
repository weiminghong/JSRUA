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


def scene_probe(mode, *, move=False):
    """One offline protocol fixture shared by worker and loopback MCP checks."""
    if mode == "graph":
        body = """return {nodes:{patch:{xyz:frame.arms.left.eef_pos}},readout:frame.effects}"""
    elif mode in ("program", "snapshot"):
        body = """
        const root = new THREE.Group()
        root.name = 'patch'
        root.position.fromArray(frame.arms.left.eef_pos)
        return {root,readout:frame.effects}"""
    else:
        raise ValueError("unknown probe mode")
    source = ("function observe(crops) { return {signal:crops.crop.rgb[0][0][0]} }\n"
              "function build(frame) {" + body + "}")
    prefix = f"    s=robo.scene\n    source={source!r}\n"
    if move:
        return prefix + """    policy='''function propose() {
        return {arm:"left",action:"move_to",node:"patch",tip:"eef",substeps:3}
    }'''
    s.reconstruct(source,{'crop':['head',0,0,1,1]},policy)
    assert 'patch' in s.components()['nodes']
    d=s.propose()
    assert d["selected"]==0 and d["basis"]=="relation" and d["intents"][0]["node"]=="patch"
    s.perform(d["ticket"])
    print("filesystem blocked")
"""
    return prefix + """\
    policy='''function propose() {
        return [0,1].map(val=>({arm:"left",node:"patch",action:"set_gripper",steps:1,val}))
    }
    function predict(h,a) { return {signal:h.measurements.at(-1).signal} }
    function value(h,p) { return p.signal }'''
    s.reconstruct(source,{'crop':['head',0,0,1,1]},policy)
    assert 'patch' in s.components()['nodes']
    offer=s.propose()
    assert offer['abstain']=='tie' and 'ticket' not in offer
    try:
        s.perform('unissued')
    except RuntimeError:
        pass
    else:
        raise AssertionError('unissued ticket accepted')
    print('scene program checked')
"""
