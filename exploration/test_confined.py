"""Checks for the WFC scene, its visibility mask, and shared collision geometry."""
import unittest

import mujoco as mj
import numpy as np

from . import confined
from .confined_run import Trial, nearby
from .confined_summary import low_crossings
from .mapping import FREE, WALL, UNKNOWN, scan
from .surface import Surface


class ConfinedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = confined.build()
        cls.data = mj.MjData(cls.model)
        mj.mj_forward(cls.model, cls.data)
        cls.height = Surface(cls.model, cls.data)
        cls.trial = Trial('adaptive')
        cls.trial.setup(cls.model, cls.data, cls.height, {})

    def test_constraints(self):
        wave = confined.layout(301)
        np.testing.assert_array_equal(wave, confined.layout(301))
        self.assertFalse(np.array_equal(wave, confined.layout(302)))
        for seed in range(301, 306):
            tiles = confined.layout(seed)
            self.assertEqual(tiles.shape, (15, 20, 2, 2))
            np.testing.assert_array_equal(tiles[:-1, :, 1, :], tiles[1:, :, 0, :])
            np.testing.assert_array_equal(tiles[:, :-1, :, 1], tiles[:, 1:, :, 0])
            for j, i in confined.fixed_pads():
                self.assertFalse(tiles[j, i].any())

    def test_physical_layers(self):
        m, d, surface = self.model, self.data, self.height
        self.assertEqual(self.trial.roofs.sum(), 17)
        self.assertGreater(surface.z.max(), .095)
        self.assertLess(surface.z.max(), .121)
        self.assertAlmostEqual(self.trial.sensor[20, 50], .329, places=5)
        self.assertTrue(np.isposinf(self.trial.sensor[20, 20]))
        self.assertLess(self.trial.sensor[35, 230], .31)
        group = np.array([0, 1, 0, 0, 0, 1], np.uint8)
        for i, j in np.random.default_rng(376).integers([0, 0], [300, 400], (200, 2)):
            pos = np.array([(j+.5)*.1, (i+.5)*.1, .17])
            dist = mj.mj_ray(m, d, pos, np.array([0., 0., -1.]), group, True, -1, None, None)
            self.assertAlmostEqual(.17-dist, surface.centres[i, j], places=5)
        # The level scan passes below the entrance. Its vertical ray sees the roof.
        self.assertGreater(scan(m, d, (2., 2., 0.), plane_z=.17)[0], 4.6)

    def test_no_lookahead_through_unknown(self):
        grid = np.zeros((300, 400), dtype=np.int8)
        pose = (4., 2., 0.)
        trial = self.trial
        trial.observe(grid, pose)
        self.assertTrue(np.isnan(trial.trace['headroom']).all())
        self.assertEqual(trial.trace['clearance'][-1], np.inf)
        grid[20, 47] = grid[35, 230] = FREE
        grid[18, 50] = WALL
        planning = trial.observe(grid, pose)
        self.assertAlmostEqual(nearby(trial.trace['headroom'], pose), .329, places=5)
        self.assertLess(trial.walker.wanted_stance, .22)
        self.assertTrue(np.isnan(trial.trace['headroom'][18, 50]))
        self.assertEqual(planning[35, 230], WALL)
        self.assertEqual(planning[20, 47], FREE)
        self.assertEqual(planning[20, 46], UNKNOWN)
        self.assertEqual(grid[35, 230], FREE)

    def test_recording_keeps_physics(self):
        view = confined.build(visual=True)
        for g in np.flatnonzero(np.isin(self.model.geom_group, [0, 1, 5])):
            geom = self.model.geom(g)
            other = view.geom(geom.name)
            for key in ('pos', 'quat', 'size', 'contype', 'conaffinity'):
                np.testing.assert_array_equal(getattr(geom, key), getattr(other, key))

    def test_crossing_requires_opposite_sides(self):
        path = np.array([[4., 2.], [5., 2.], [4., 2.], [5., 2.], [7., 2.],
                         [5., 2.], [4., 2.], [5., 2.]])
        self.assertEqual(low_crossings(301, path)[0], 2)
        self.assertNotIn(0, low_crossings(302, path))
        self.assertEqual(low_crossings(301, np.array([[34., 3.], [34., 5.], [34., 7.]]))[5], 1)

    def test_entrance_conditions(self):
        self.assertEqual(len({next(confined.roofs(s))[4] for s in range(301, 306)}), 5)
