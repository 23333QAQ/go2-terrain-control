"""Synthetic paired tests of the observed-height cost, including the home leg."""
import unittest

import numpy as np

from exploration.mapping import FREE, UNKNOWN, WALL, RES
from exploration.planner import Explorer
from exploration.risk import RiskExplorer


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((80, 120), FREE, np.int8)
        self.z = np.zeros_like(self.grid, np.float32)
        self.pose = np.array([2.05, 4.05, 0.])
        self.home = (9.05, 4.05)
        self.nav = RiskExplorer(self.home)
        self.base = Explorer('gain', self.home)

    def plan(self):
        self.nav.observe(self.grid, self.z, self.pose)
        for planner in (self.base, self.nav):
            planner.plan(0., self.pose, self.grid)
            self.assertFalse(planner.issue)

    def maximum(self, planner):
        nodes = np.vstack([self.pose[:2], *planner.path])
        line = np.linspace(nodes[:-1], nodes[1:], 401).reshape(-1, 2)
        x, y = np.floor(line / RES).astype(int).T
        return self.nav.risk[y, x].max()

    def test_flat_terrain_matches_gain_exactly(self):
        self.grid[:, 100:] = UNKNOWN
        self.grid[10:55, 52:55] = WALL
        self.z.fill(.04)  # A constant elevation has no step edges.
        self.plan()
        self.assertFalse(self.nav.risk.any())
        np.testing.assert_array_equal(self.nav.path, self.base.path)

    def test_unknown_heights_and_occupied_cells_do_not_induce_risk(self):
        self.grid[:, 60:] = UNKNOWN
        self.grid[:, 58:60] = WALL
        self.z[:, 58:] = .07
        self.z[:20] = np.nan
        self.nav.observe(self.grid, self.z, self.pose)
        self.assertFalse(self.nav.risk.any())
        self.z[34, 40] = .03
        self.nav.observe(self.grid, self.z, self.pose)
        self.assertAlmostEqual(self.nav.risk[34, 43], .5)
        self.assertEqual(self.nav.risk[34, 44], 0.)
        self.z[34, 40] = np.nan
        self.nav.observe(self.grid, self.z, self.pose)
        self.assertFalse(self.nav.risk.any())

    def test_subcell_relief_is_masked_then_changes_the_route(self):
        span = np.zeros_like(self.z)
        span[33:47,44:60] = .048
        self.grid[:,44:60] = UNKNOWN
        self.nav.observe(self.grid,self.z,self.pose,span)
        self.assertFalse(self.nav.risk.any())
        self.grid[:,44:60] = FREE
        self.nav.observe(self.grid,self.z,self.pose,span)
        self.nav.plan(0.,self.pose,self.grid)
        self.assertTrue(self.nav.returning)
        self.assertGreater(self.nav.risk[40,50],1.)
        self.assertEqual(self.maximum(self.nav),0.)

    def test_return_shortcuts_cannot_undo_detour(self):
        self.z[33:47, 44:60] = .06
        self.plan()
        self.assertTrue(self.nav.returning)
        np.testing.assert_allclose(self.nav.goal, self.home)
        self.assertEqual(self.maximum(self.base), 1.)
        self.assertEqual(self.maximum(self.nav), 0.)

    def test_risk_changes_frontier_choice(self):
        self.grid[:, 100:] = UNKNOWN
        self.z[33:47, 44:60] = .06
        self.plan()
        self.assertFalse(self.nav.returning)
        self.assertGreater(self.nav.goal[0], 9.)
        self.assertFalse(np.array_equal(self.nav.goal, self.base.goal))
        self.assertEqual(self.maximum(self.nav), 0.)

    def test_mandatory_crossing_is_not_an_obstacle(self):
        self.z[:, 44:60] = .07
        self.plan()
        np.testing.assert_allclose(self.nav.goal, self.home)
        self.assertEqual(self.maximum(self.nav), 1.)

    def test_new_observation_updates_active_route(self):
        self.plan()
        self.z[33:47, 44:60] = .06
        self.nav.observe(self.grid, self.z, self.pose)
        self.nav.command(2., self.pose, self.grid, None)
        self.assertEqual(self.maximum(self.nav), 0.)
        self.assertFalse(self.nav.recent)


if __name__ == '__main__':
    unittest.main()
