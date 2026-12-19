"""Physical consistency checks for the mixed terrain and stage-two transfer."""
import unittest

import mujoco as mj
import numpy as np
from exploration import world
from exploration.policy import Actor, PolicyWalker, ACTOR, ADAPTED
from exploration.run import pose_of
from exploration.surface import Surface


class RoughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = world.build(52, rough=True)
        d = mj.MjData(cls.m)
        mj.mj_forward(cls.m, d)
        cls.surface = Surface(cls.m, d)

    def test_height_sensor_matches_physical_rays(self):
        m = self.m
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        h = self.surface.z
        self.assertLessEqual(h.max(), .070001)
        self.assertTrue(305 < (h > 0).sum()*.02**2 < 315)
        mask = np.array([0, 1, 0, 0, 0, 1], np.uint8)
        for x, y in np.random.default_rng(777).integers([0,0], h.shape[::-1], size=(300,2)):
            start = np.array([(x+.5)/50,(y+.5)/50,1.])
            dist = mj.mj_ray(m, d, start, np.array([0.,0.,-1.]), mask, True, -1, None, None)
            self.assertAlmostEqual(h[y,x], 1.-dist, places=5)

    def test_no_unknown_or_wall_heights(self):
        grid = np.zeros_like(self.surface.centres, dtype=np.int8)
        grid[:100] = 1
        grid[100:200] = 2
        np.testing.assert_array_equal(np.isfinite(self.surface.observed(grid)), grid == 1)

    def test_yaw_and_braking(self):
        for direction in [-1,1]:
            d = mj.MjData(self.m)
            w = PolicyWalker(self.m, d, self.surface)
            for _ in range(100):
                w.step(0., .5*direction)
            self.assertGreater(pose_of(d)[2]*direction, .48)
            self.assertTrue(w.active)
            self.assertGreater(w.work, 0.)
            for _ in range(30):
                w.step(0.,0.)
            self.assertFalse(w.active)
            self.assertGreater(d.qpos[2], .18)
            self.assertTrue(np.all(d.xfrc_applied == 0))
            self.assertTrue(np.all(d.qfrc_applied == 0))
            self.assertAlmostEqual(d.time, 2.6)

    def test_transfer_and_observation(self):
        old, new = Actor(ACTOR), Actor(ADAPTED)
        d = mj.MjData(self.m)
        w = PolicyWalker(self.m, d, self.surface)
        w.w = .5
        obs = w.observation(.42, 0.)
        self.assertEqual(obs.shape, (80,))
        self.assertAlmostEqual(obs[52], -.2)
        self.assertFalse(np.allclose(old(obs), new(obs)))
        f = PolicyWalker(self.m, d, self.surface, frozen=True)
        f.w = .5
        self.assertEqual(f.observation(.42, 0.)[52], 0)
        self.assertEqual(old(obs).shape, (12,))
