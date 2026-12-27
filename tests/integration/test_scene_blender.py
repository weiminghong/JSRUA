"""Offline numeric Blender validation using synthetic cameras and no actuator."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import jsrua.memory.observations as memory9
from tests.integration.test_public import _scene


class BlenderProgram(TestCase):
    def test_render_and_extract(self):
        hulls = [(np.full(3, -.01), np.full(3, .01), None, None)] * 4
        with patch.object(memory9, '_robot_hulls', return_value=hulls):
            s = _scene(empty=True)
            events = []
            s._m._write = events.append
            p = s.program()
            body = p.object('panel', views={'head': [48,48]}, shape='box',
                            position=[0.,0.,.61], size=[.036,.036,.02])
            p.prepare('stage', body, 'right')
            graph = s.compile(p)
            self.assertTrue(graph['ready'], graph.get('issues'))
            component = graph['components']['panel']
            self.assertEqual(component['site_source'], 'rgbd')
            self.assertAlmostEqual(component['site_m'][2], .60)
            self.assertEqual(component['solid_hypothesis']['position'][2], .61)
            self.assertFalse(component['contact_authorized'])
            self.assertTrue(any(e['op']=='solid_check' for e in events))
            self.assertFalse(any(e['op']=='plan_in' for e in events))
            # A contradictory volume cannot replace a measured component.
            invalid = s.program()
            invalid.object('panel', views={'head': [48,48]}, shape='box',
                           position=[0.,0.,.31], size=[.036,.036,.02])
            self.assertFalse(s.compile(invalid)['ready'])
            current = s.components()
            self.assertEqual(current['generation'], graph['generation'])
            self.assertIsNone(current['components']['panel']['solid_hypothesis'])
            self.assertEqual(current['actions']['stage']['status'], 'identity_review')
            self.assertEqual(s._m.st.step, 0)
