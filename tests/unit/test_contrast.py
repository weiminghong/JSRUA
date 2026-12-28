import unittest

import numpy as np

from jsrua.runtime.contrast import (
    boolean_branches, capture_medians, contrast, displacements, inverted,
)


class ContrastTests(unittest.TestCase):
    def test_only_boolean_direct_calls(self):
        source = """
def flag(x):
    if x: return True
    return False
def other(x):
    return True
def numeric(x):
    return 1
def predict(x):
    return flag(x), numeric(x)
"""
        self.assertEqual(boolean_branches(source), ["flag"])
        self.assertTrue(inverted(source, "flag").startswith(source))
        for key in ("other", "numeric", "unknown", "predict"):
            with self.assertRaises(ValueError):
                inverted(source, key)

    def test_translations_require_complete_coordinates(self):
        keys = list("xyz")
        old = dict(x=1, y=2, z=3)
        new = dict(z=0, y=1, x=3)
        np.testing.assert_array_equal(displacements(keys, old, [old, new]),
                                      [[0, 0, 0], [2, -1, -3]])
        for z in (np.nan, None, np.inf):
            self.assertIsNone(displacements(keys, old, [dict(new, z=z)]))
        self.assertIsNone(displacements(keys, {}, [old]))
        with self.assertRaises(ValueError):
            displacements(list("xxz"), old, [new])

    def test_occlusion_conflict_and_missing_do_not_vote(self):
        points = np.zeros((6, 3))
        def read(x):
            bits = ([[1, 0, 1, 0, 1, 1], [0, 1, 1, 0, 0, 0]]
                    if x[0, 0] == 0 else
                    [[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0]])
            return np.array(bits, dtype=bool)
        self.assertEqual(contrast(points, np.array([[0]*3, [1]*3]), read), (1, 1))
        with self.assertRaises(ValueError):
            contrast(points, [0, 1], lambda x: np.ones((2, 3), dtype=bool))
        with self.assertRaises(ValueError):
            contrast(points, [0], read)

    def test_capture_fixed_fixture_only(self):
        # This test contains only the fixed fixture below, never model input.
        fixture = """
def measure(rgb, xyz, state):
    points = xyz['cam'].reshape(-1, 3)[::2]
    center = np.median(points, axis=0)
    return dict(zip("abc", center), **state)
"""
        saved = np.median
        env = {"np": np}
        exec(capture_medians(fixture), env)
        cloud = np.arange(18.).reshape(2, 3, 3)
        def call(**kwargs):
            return env["measure"]({}, {"cam": cloud}, kwargs)
        self.assertEqual(call()["groups"], [
            dict(keys=list("abc"), ids=[0, 2, 4], count=3, camera="cam")])
        self.assertEqual(call(ambiguous=6.)["groups"], [])
        cloud[0, 1] = cloud[0, 0]
        self.assertEqual(call()["groups"], [])
        self.assertIs(np.median, saved)


if __name__ == "__main__":
    unittest.main()
