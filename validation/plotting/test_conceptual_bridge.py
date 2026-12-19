"""Independent checks of the finite example and sign conventions in SI S1–S4."""

import unittest

import numpy as np

from figure1_conceptual_bridge import bridge, rotor, short_arc


class ConceptualBridgeTest(unittest.TestCase):
    def test_axial_equal_norm_rows_are_identical(self):
        t = 0.45
        tau = 0.3
        rows = bridge(np.array([t, 0.0]), np.array([[t, 0], [-t, 0]]), tau)
        p = 1 / (1 + np.exp(-2 * t**2 / tau))
        np.testing.assert_allclose(rows, [[p, 1 - p]] * 3, atol=1e-14, rtol=0)

    def test_rotating_keys_need_the_defect(self):
        q = np.array([0.56, 0.08])
        a = np.deg2rad([55, 145, 215, 305])
        k = 0.92 * np.column_stack((np.cos(a), np.sin(a)))
        g, x, corrected = bridge(q, k, 0.30)
        np.testing.assert_allclose(g, corrected, atol=1e-14, rtol=0)
        self.assertGreater(np.max(np.abs(g - x)), 0.01)
        np.testing.assert_allclose(g, [0.5413, 0.0469, 0.0338, 0.3779], atol=5e-5, rtol=0)

    def test_short_arc_uses_nearest_lift(self):
        q, r = rotor(np.array([[0.0, 0.0], [0.1, -0.4]]))
        path = short_arc(q, -r)
        np.testing.assert_allclose(path, short_arc(q, r))
        np.testing.assert_allclose(path[[0, -1]], [q, r], atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(path, axis=1), 1, atol=1e-14, rtol=0)

    def test_unequal_keys_across_branch(self):
        g, x, corrected = bridge(np.zeros(2), np.array([[0.0, 0.0], [2.0, 0.0]]), 1.0)
        np.testing.assert_allclose(x, [0.5, 0.5])
        self.assertAlmostEqual(np.log(g[0] / g[1]), (np.pi - 2) ** 2 / 2)
        np.testing.assert_allclose(g, corrected, atol=1e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
