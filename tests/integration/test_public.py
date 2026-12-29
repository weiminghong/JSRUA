"""Portable, synthetic RGB-D decision-API smoke tests.

Run python -m unittest tests.integration.test_public. Requires external calibration and WorldRUA at import. No backend, renderer, network
or recorded episodes. Only the hardware boundary and visual robot hulls are
stubbed. This suite does not evaluate physical success or collision safety.
"""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import jsrua.scene.registration as authored
import jsrua.memory.observations as memory9


def _forbidden(*args, **kwargs):
    raise AssertionError('the fixture cannot move')


def _view(offset):
    # Rectified pinholes observing a fronto-parallel coloured patch.
    k = np.array([[300., 0., 48.], [0., 300., 48.], [0., 0., 1.]])
    e = np.column_stack([np.eye(3), [-offset, 0., 0.]])
    r, c = np.indices((97, 97))
    depth = .6
    xyz = depth * (np.stack((c, r, np.ones_like(r)), axis=2) @ np.linalg.inv(k).T)
    xyz[:, :, 0] += offset
    inside = np.max(np.abs(xyz[:, :, :2]), axis=2) <= .02401
    rgb = np.full(xyz.shape, 210, dtype=np.uint8)
    rgb[inside] = (32, 116, 192)
    return xyz, rgb, k, e


def _scene(*, empty=False):
    env = SimpleNamespace(plan_arm_path=_forbidden, step=_forbidden)
    primitives = SimpleNamespace(env=env, apply_qpos_updates=_forbidden, set_gripper=_forbidden)
    backend = SimpleNamespace(toolkit=SimpleNamespace(_primitives=primitives))
    robot = SimpleNamespace(_backend=backend, _stateful=_forbidden, move_to=_forbidden)
    m = authored.MeasuredStore(robot, '.')
    m._write = lambda event: None
    hands = {side: SimpleNamespace(gripper=1., tcp_pos=[x, -.3, .92],
                                  tcp_quat=[1., 0., 0., 0.], eef_pos=[x-.12, -.3, .92])
             for side, x in [('left', -.3), ('right', .3)]}
    m.st = SimpleNamespace(arm=hands.get, step=0, terminated=False, truncated=False)
    m.frames = {'head': _view(0.), 'right_wrist': _view(.04)}
    s = m.interface = authored.Scene(m)
    if empty:
        m.mem.observe(m.st, m.frames)
        m._program = 1
        m._fresh = False
        return s
    patch_points = m.frames['head'][0][36:61:2, 36:61:2]
    v = np.arange(13*13).reshape((13, 13))[:-1, :-1].ravel()
    faces = np.vstack((np.column_stack((v, v+1, v+13)), np.column_stack((v+1, v+14, v+13))))
    obj = dict(camera='head', rc=[48, 48], status='corroborated', scale=.002,
               views=list(m.frames), color=[32, 116, 192], sigma=.006,
               center=[0., 0., .6], anchor=[0., 0., .6], size=[.048, .048, .002],
               mesh=dict(vertices=patch_points.reshape(-1, 3).tolist(), faces=faces.tolist()))
    uid, = m.mem.observe(m.st, m.frames, [obj])
    m.mem.bind('sample', uid)
    m.labels['sample'] = uid
    m.intent['sample'] = dict(role='object', arm=None, parent=None)
    s._live['sample'] = dict(shape='surface', role='object', parent=None, step=0)
    return s


class PublicContract(TestCase):
    def setUp(self):
        # The analytic hands are far outside the view. Skip visual mesh loading.
        hulls = [(np.full(3, -.01), np.full(3, .01), None, None)] * 4
        stub = patch.object(memory9, '_robot_hulls', return_value=hulls)
        stub.start()
        self.addCleanup(stub.stop)
        self.s = _scene()

    def test_measured_pose_miss_is_local_to_one_goal(self):
        import jsrua.planning.decisions as decisions
        import jsrua.revision.feedback as feedback10
        import jsrua.revision.policy as policy14
        s = self.s
        m = s._m
        uid = m.labels['sample']
        version = m.mem.get(uid)['version']
        hand = m.st.arm('right')
        command = dict(arm='right', xyz=[.15, -.1, .8], quat=[1., 0., 0., 0.])
        # A measured partial move leaves the hand short of the commanded pose.
        after = SimpleNamespace(eef_pos=[.15, -.15, .8], tcp_pos=[.27, -.15, .8],
                                tcp_quat=command['quat'], gripper=1.)
        f = feedback10.measure(hand, after, 'move_to', command, True,
                               executed_steps=4, held=False)
        self.assertFalse(f['pose_ok'])
        m._feedback = dict(f, step=m.st.step)
        first = dict(kind='inspect', origin='inspect', step=m.st.step, name='sample',
                     arm='right', uid=uid, version=version, proxy='feasible',
                     tcp=[.27, -.1, .8], quat=[-1., 0., 0., 0.], contact=False)
        other = dict(first, tcp=[.27, -.2, .8])
        with patch.object(decisions, 'candidates', return_value=([first, other], None)):
            def choices():
                return decisions.menu(s, 'sample', 'right', remember=False)['options']
            self.assertEqual(choices(), [first, other])
            policy14.feedback(m, 'right', 'move_to', None, None)
            self.assertEqual(choices(), [first, other])
            policy14.feedback(m, 'right', 'move_to', 'sample', version)
            self.assertEqual(choices(), [other])
            self.assertFalse(m._decision_receipt['contact_authorized'])
            s._revision += 1
            self.assertEqual(choices(), [first, other])

    def test_reanchor_feedback_has_an_executable_edit_without_motion(self):
        import jsrua.planning.decisions as decisions
        s = self.s
        m = s._m
        m._program = 1
        m.frames['right_wrist'][0][48, 28] = [-.004, 0., .66]
        m.st.step += 1
        m.mem.observe(m.st, m.frames)
        m._measurement_step = m.st.step
        report = decisions.update(s)
        self.assertEqual(report['proposal']['kind'], 'reanchor')
        self.assertIn('s.reanchor(', report['api'])
        self.assertNotIn('s.execute(', report['api'])
        self.assertIsNone(s.where('sample')['xyz'])
        before = s._revision
        m._program += 1
        name = report['name']
        d = s.decide(name, height=report['height'])
        self.assertEqual(d['proposal']['kind'], 'reanchor')
        result = s.reanchor(name, **d['proposal']['measurement'])
        self.assertTrue(result['ok'])
        self.assertEqual(result['uid'], report['proposal']['measurement']['uid'])
        self.assertFalse(result['contact_authorized'])
        self.assertEqual(s._revision, before + 1)
        self.assertIsNotNone(s.where(name)['xyz'])
        self.assertEqual(m.st.step, 1)

    def test_program_rechecks_a_lost_site_and_rejects_a_changed_offer(self):
        from copy import deepcopy
        s = self.s
        m = s._m
        m._program = 1
        p = s.program()
        p.prepare('stage', p.use('sample'), 'right')
        uid = s.compile(p)['components']['sample']['uid']
        m.frames['right_wrist'][0][48, 28] = [-.004, 0., .66]
        m.st.step += 1
        m.mem.observe(m.st, m.frames)
        m._measurement_step = m.st.step
        a = s.propose('stage')
        self.assertEqual(a['next'], 'reanchor')
        changed = deepcopy(a)
        changed['plan']['proposal']['measurement']['rc'][0] += 1
        self.assertEqual(s.perform(changed, allow_look=True)['next'], 'review')
        self.assertIsNone(s.where('sample')['xyz'])
        a = s.propose('stage')
        result = s.perform(a, allow_look=True)
        self.assertEqual(result['primitive_requests'], 0)
        self.assertTrue(result['edit']['ok'])
        self.assertFalse(result['contact_authorized'])
        self.assertEqual(result['recipe']['status'], 'preview')
        self.assertEqual(s.components()['components']['sample']['uid'], uid)
        self.assertEqual(s.perform(a, allow_look=True)['next'], 'review')
        self.assertEqual(m.st.step, 1)

    def test_program_invalid_depth_preserves_prior_graph(self):
        s = self.s
        p = s.program()
        p.use('sample')
        old = s.compile(p)
        p = s.program()
        p.object('new', views={'head': [3, 3], 'right_wrist': [80, 80]})
        failed = s.compile(p)
        self.assertFalse(failed['ready'])
        self.assertEqual(s.components()['generation'], old['generation'])
        self.assertNotIn('new', s._live)
        self.assertNotIn('new', s._m.labels)

    def test_refocus_then_refuse_stale_decision(self):
        s = self.s
        initial = s.surface('sample')
        self.assertTrue(initial['point_paired'])
        # An edge occludes just the projected anchor in camera two.
        m = s._m
        m.frames['right_wrist'][0][48, 28] = [-.004, 0., .66]
        m.st.step += 1
        m.mem.observe(m.st, m.frames)
        m._measurement_step = m.st.step
        current = s.surface('sample')
        self.assertEqual(current['step'], 1)
        self.assertEqual(current['uid'], initial['uid'])
        self.assertEqual(current['support'], 'supported')
        self.assertIsNone(s.where('sample')['xyz'])
        d = s.decide('sample', 'right')
        self.assertEqual(d['proposal']['kind'], 'reanchor')
        accepted = s.advance(d, allow_look=True)
        self.assertTrue(accepted['edit']['ok'])
        self.assertEqual(accepted['primitive_requests'], 0)
        self.assertFalse(accepted['contact_authorized'])
        self.assertIsNotNone(s.where('sample')['xyz'])
        stale = s.advance(d, allow_look=True)
        self.assertEqual((stale['next'], stale['primitive_requests']), ('review', 0))

    def test_expired_measurement(self):
        s = self.s
        s._m._measurement_step = None
        self.assertFalse(s.surface('sample')['current_measurement'])
        plan = s.decide('sample', 'right')
        stale = s.advance(plan, allow_look=True)
        self.assertEqual(stale['primitive_requests'], 0)
        self.assertFalse(stale['completed'])
        s._m.st.terminated = True
        self.assertEqual(s.advance(plan)['next'], 'stop')

    def test_tangent_estimate_cannot_change_depth_or_authorize_contact(self):
        s = self.s
        data = s.surface('sample')
        args = dict(camera='right_wrist', rc=data['surface_rc']['right_wrist'],
                    uid=data['uid'], step=data['step'], version=data['version'],
                    working_tcp=[.01, .01, .8], normal=[0., 0., 1.])
        estimate = s.lateral('sample', 'right', **args)
        self.assertEqual(estimate['status'], 'estimate')
        self.assertAlmostEqual(estimate['tangent_delta_m'][2], 0.)
        self.assertFalse(estimate['motion_authorized'] or estimate['contact_authorized'])
        self.assertEqual(s.lateral('sample', 'left', **args)['status'], 'unknown')
        args['version'] += 1
        self.assertEqual(s.lateral('sample', 'right', **args)['status'], 'unknown')
