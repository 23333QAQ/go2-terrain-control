"""Short deterministic exploration checks, without rendering or writing a run."""
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from exploration import world
from exploration.mapping import BEAMS, FREE, Mapper, RANGE, RES, UNKNOWN, WALL, scan
from exploration.planner import Explorer
from exploration.run import pose_of
from exploration.walk import DT, Walker


class LaserMapTests(unittest.TestCase):
    def test_first_return_occludes_far_wall_after_rotation(self):
        # Two parallel walls at x=6 and x=7. The sensor faces north.
        model = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <geom type="box" pos="6.1 3.05 .5" size=".1 2.5 .5" group="0"/>
              <geom type="box" pos="7.1 3.05 .5" size=".1 2.5 .5" group="0"/>
              <body pos="4.05 3.05 .3"><freejoint/>
                <geom type="sphere" size=".2" group="3"/>
              </body>
            </worldbody></mujoco>""")
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        pose = (4.05, 3.05, np.pi / 2)
        ranges = scan(model, data, pose)
        self.assertAlmostEqual(ranges[3 * BEAMS // 4], 1.95)
        self.assertEqual(ranges[0], RANGE)
        mapper = Mapper(12, 10)
        mapper.update(pose, ranges)
        self.assertEqual(mapper.grid[30, 59], FREE)
        self.assertEqual(mapper.grid[30, 60], WALL)
        self.assertTrue((mapper.grid[30, 61:73] == UNKNOWN).all())

    def test_no_echo_clears_only_within_range(self):
        mapper = Mapper(12, 10)
        mapper.update((4.05, 3.05, 0.), np.full(BEAMS, RANGE))
        self.assertFalse((mapper.grid == WALL).any())
        self.assertEqual(mapper.grid[30, 94], FREE)
        self.assertEqual(mapper.grid[30, 96], UNKNOWN)
        self.assertEqual(mapper.grid[-1, -1], UNKNOWN)

    def test_ros_export_flips_north_up_without_transposing(self):
        mapper = Mapper(3 * RES, 2 * RES)
        mapper.grid[:] = [[FREE, UNKNOWN, WALL], [WALL, FREE, UNKNOWN]]
        with patch.object(Path, 'write_bytes', autospec=True) as pgm, \
             patch.object(Path, 'write_text', autospec=True) as yaml:
            mapper.save('out')
        pgm.assert_called_once_with(Path('out/map.pgm'),
                                    b'P5\n3 2\n255\n' + bytes([0, 254, 205, 254, 205, 0]))
        path, metadata = yaml.call_args.args
        self.assertEqual(path, Path('out/map.yaml'))
        values = dict(line.split(': ', 1) for line in metadata.splitlines())
        self.assertEqual(values['image'], 'map.pgm')
        self.assertEqual(values['origin'], '[0.0, 0.0, 0.0]')
        self.assertEqual(float(values['resolution']), RES)
        self.assertEqual(values['negate'], '0')
        self.assertLess(float(values['free_thresh']), 1 - 205 / 255)
        self.assertGreater(float(values['occupied_thresh']), 1 - 205 / 255)


class PlanningTests(unittest.TestCase):
    def test_detour_to_frontier_and_return(self):
        for mode in ('nearest', 'gain'):
            with self.subTest(mode=mode):
                grid = np.full((80, 110), FREE, np.int8)
                grid[:50, 49:51] = WALL  # x=4.9–5.1, y=0–5 m.
                grid[:, 88:] = UNKNOWN
                home = np.array([2.05, 2.05, 0.])
                nav = Explorer(mode, home[:2])
                nav.plan(0., home, grid)
                self.assertFalse(nav.issue)
                self.assertFalse(nav.returning)
                self.assertGreater(nav.goal[0], 5.1)
                # Check the actual smoothed segments, independently of planner masks.
                points = np.vstack([home[:2], *nav.path])
                xy = np.linspace(points[:-1], points[1:], 501).reshape(-1, 2)
                i, j = np.floor(xy / RES).astype(int).T
                self.assertTrue((grid[j, i] == FREE).all())
                dx = np.maximum(np.abs(xy[:, 0] - 5.) - .1, 0.)
                dy = np.maximum(xy[:, 1] - 5., 0.)
                self.assertGreaterEqual(np.hypot(dx, dy).min(), .46)
                grid[:, 88:] = FREE
                nav.plan(10., np.r_[nav.goal, 0.], grid)
                self.assertTrue(nav.returning)
                np.testing.assert_allclose(nav.goal, home[:2])
                self.assertEqual(nav.command(20., home, grid, np.full(BEAMS, RANGE)), (0., 0.))
                self.assertTrue(nav.finished)

    def test_sealed_frontier_does_not_trigger_wall_crossing(self):
        grid = np.full((80, 110), FREE, np.int8)
        grid[:, 49:51] = WALL
        grid[:, 88:] = UNKNOWN
        nav = Explorer('gain', (2.05, 2.05))
        nav.plan(0., np.array([3.05, 2.05, 0.]), grid)
        self.assertTrue(nav.returning)
        self.assertEqual(nav.goals, 0)
        np.testing.assert_allclose(nav.goal, nav.home)


class PhysicsTests(unittest.TestCase):
    def test_scoring_boxes_match_collision_and_replay(self):
        seed = 17
        boxes = world.obstacles(seed)
        physics = world.build(seed)
        replay = world.build(seed, visual=True)
        for m in (physics, replay):
            solid = m.geom_group == 0
            self.assertTrue((m.geom_type[solid] == mj.mjtGeom.mjGEOM_BOX).all())
            self.assertTrue((m.geom_contype[solid] != 0).all())
            self.assertTrue((m.geom_quat[solid, 0] == 1).all())
            pos, half = m.geom_pos[solid, :2], m.geom_size[solid, :2]
            np.testing.assert_allclose(np.column_stack((pos - half, pos + half)), boxes)
        for key in ('geom_pos', 'geom_size'):
            np.testing.assert_allclose(getattr(physics, key)[physics.geom_group == 0],
                                       getattr(replay, key)[replay.geom_group == 0])
        self.assertFalse(replay.geom_contype[replay.geom_group == 4].any())

    def test_go2_walk_and_turn_are_physics_driven(self):
        m = world.build()
        d = mj.MjData(m)
        walker = Walker(m, d, *world.START)
        initial = d.qpos.copy()
        # Without integration, the controller must not move any joint or the base.
        with patch.object(mj, 'mj_step'):
            walker.step(.35, .5)
        np.testing.assert_array_equal(initial, d.qpos)
        for _ in range(100):
            walker.step(.35, 0.)
        self.assertGreater(d.qpos[0] - initial[0], .45)
        self.assertLess(abs(d.qpos[1] - initial[1]), .2)
        for _ in range(100):
            walker.step(0., .5)
        self.assertAlmostEqual(d.time, 200 * DT)
        self.assertGreater(pose_of(d)[2], .6)
        self.assertGreater(d.qpos[2], .2)
        self.assertTrue(np.isfinite(d.qpos).all())


if __name__ == '__main__':
    unittest.main()
