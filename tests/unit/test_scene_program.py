"""Offline graph invariants. No assets, network, simulator or model."""
from types import SimpleNamespace
from unittest import TestCase
import json

from jsrua.scene.program import Program, propose, install


class SceneStub:
    def __init__(self):
        self.points = {'body': [0., 0., .2], 'rim': [.01, 0., .3],
                       'ref': [.04, 0., .4], 'other': [.3, .2, .6]}
        self._live = {n: dict(role='object', parent=None) for n in self.points}
        self._live['rim'] = dict(role='part', parent='body')
        self._draft = {}
        self._graph = None
        self._revision = 0
        mem = SimpleNamespace(_step=0, get=lambda uid: dict(state='visible', version=1))
        self._m = SimpleNamespace(st=SimpleNamespace(step=0, terminated=False, truncated=False),
                                  labels={n:'id_'+n for n in self.points}, mem=mem,
                                  _write=lambda e: None)
        self.previews = []

    def where(self, name):
        return dict(xyz=self.points[name], xyz_kind='surface_estimate')

    def surface(self, name):
        return dict(support='supported', samples=10, point_paired=True)

    def _stale(self, name):
        return False

    def components(self):
        return self._graph.refresh(self)

    def decide(self, name, arm, *, height):
        self.previews.append((name,arm,height))
        return dict(proposal=dict(kind='inspect'))


def build(s):
    p = Program(0,0)
    for label in s.points:
        p.use(label)
    near = p.relate('close', 'near', 'rim', 'ref', margin=.25)
    p.relate('taller', 'above', 'other', 'body')
    p.prepare('pick', 'rim', 'right', requires=[near], above='ref')
    p.prepare('independent', 'other', 'left')
    return p


class Dependencies(TestCase):
    def setUp(self):
        self.s = SceneStub()
        self.p = build(self.s)
        self.first = install(self.s, self.p)

    def test_only_dependent_height_and_relation_change(self):
        s = self.s
        self.assertEqual(s.components()['recomputed'], [])
        propose(s, 'pick')
        self.assertAlmostEqual(s.previews[-1][-1], .18)
        s.points['ref'][2] = .45
        updated = s.components()
        self.assertEqual(updated['recomputed'], ['close','pick'])
        self.assertEqual(updated['versions']['independent'], 1)
        propose(s, 'pick')
        self.assertAlmostEqual(s.previews[-1][-1], .23)
        self.assertEqual(s.previews[-1][:2], ('rim','right'))
        self.assertEqual(updated['components']['rim']['parent'], 'body')
        json.dumps(updated, allow_nan=False)

    def test_guard_unknown_false_and_recovery(self):
        s = self.s
        s.points['ref'] = None
        self.assertIsNone(s.components()['relations']['close']['value'])
        self.assertEqual(propose(s, 'pick')['reason'], 'missing_evidence')
        s.points['ref'] = [1., 0., .45]
        self.assertIs(s.components()['relations']['close']['value'], False)
        self.assertEqual(propose(s, 'pick')['reason'], 'condition_false')
        self.assertFalse(s.previews)
        s.points['ref'] = [.04, 0., .4]
        self.assertEqual(propose(s, 'pick')['next'], 'inspect')

    def test_parent_rebound_and_expired_measurement(self):
        s = self.s
        s._m.labels['body'] = 'unrelated'
        self.assertEqual(propose(s, 'pick')['reason'], 'identity_review')
        self.assertIsNone(s.components()['components']['rim']['site_m'])
        s._m._measurement_step = None
        self.assertIsNone(s.components()['relations']['taller']['value'])
        self.assertEqual(propose(s,'independent')['next'], 'review')

    def test_detached_output_and_source(self):
        self.first['actions']['pick']['requires'].clear()
        self.p.actions['pick']['height'] = 9.
        now = self.s.components()
        self.assertEqual(now['actions']['pick']['requires'], ['close'])
        self.assertEqual(now['actions']['pick']['height'], .08)
        self.assertFalse(now['actions']['pick']['contact_authorized'])

    def test_program_feedback_retains_in_call_changes(self):
        s = self.s
        graph = s._graph
        graph.pending.clear()
        s.points['ref'] = None
        s.components()
        feedback = graph.feedback(s)
        self.assertEqual(feedback['recomputed'], ['close','pick'])
        self.assertEqual(feedback['actions']['pick']['status'], 'missing_evidence')
        self.assertEqual(feedback['actions']['independent']['status'], 'preview')
        self.assertFalse(s.previews)

    def test_invalid_declarations_never_replace_program(self):
        s = self.s
        for change in ('missing','cycle','stale','condition'):
            p = build(s)
            if change=='missing':
                del p.nodes['body']
            if change=='cycle':
                p.nodes['body'] = dict(parent='rim', role='part')
            if change=='stale':
                p.frame = (1,0)
            if change=='condition':
                p.prepare('bad','rim','left',requires=['nothing'])
            with self.assertRaises(ValueError):
                install(s,p)
            self.assertEqual(s.components()['generation'], 1)
        with self.assertRaises(ValueError):
            self.p.use('body')
        with self.assertRaises(ValueError):
            self.p.prepare('unsafe','body','right',height=float('nan'))

    def test_hypothesis_expires(self):
        s = self.s
        p = build(s)
        p.relate('contained','inside','rim','body')
        g = install(s,p)
        self.assertIsNone(g['relations']['contained']['value'])
        self.assertFalse(g['relations']['contained']['contact_authorized'])
        s._m.st.terminated = True
        self.assertIsNone(s.components()['components']['body']['site_m'])
