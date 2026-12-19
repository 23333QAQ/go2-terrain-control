"""Regression tests for the physical ascent, scan history and paired results."""
import csv
import json
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from .lidar import Survey
from .navigate import Pilot
from .scene import build, START, STEPS, RISER, EDGE, TREAD, Surfaces
from .viewer import points


RESULTS = Path(__file__).resolve().parents[2]/'results/yaoqi/terrace'


class TerraceTests(unittest.TestCase):
    def test_six_horizontal_collision_surfaces(self):
        m = build()
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        probe = Surfaces(m)
        layer = np.array([0,0,0,0,0,1],np.uint8)
        for k in range(STEPS):
            x = EDGE+(k+.5)*TREAD
            geom = np.zeros(1, np.int32)
            pos = np.array([x,START[1],1.])
            dist = mj.mj_ray(m,d,pos,np.array([0.,0.,-1.]),layer,True,-1,geom,None)
            self.assertEqual(geom[0],m.geom(f'tread_{k+1}').id)
            self.assertAlmostEqual(1-dist,(k+1)*RISER,places=6)
            self.assertAlmostEqual(1-dist,float(probe.ground(x,START[1])),places=6)

    def test_no_map_prior_and_measured_elevation(self):
        m = build()
        d = mj.MjData(m)
        s = Survey(m)
        self.assertTrue(np.isnan(s.height).all())
        self.assertFalse(s.roof.any() or s.wall.any())
        with np.load(RESULTS/'trace.npz') as log:
            d.qpos[:] = log['q'][0]
            mj.mj_forward(m,d)
            s.scan(d)
            self.assertGreater(np.isfinite(s.height).sum(), 500)
            self.assertTrue(np.isnan(s.height[:,90:]).all())  # out of range
            self.assertFalse(s.points()[0].shape[0] == 0)
            for x in np.flatnonzero(np.isfinite(s.height[22,40:65]))+40:
                self.assertAlmostEqual(float(s.height[22,x]),
                                       float(log['height'][0,22,x]),places=4)

    def test_continuous_ascent_and_return(self):
        stats = json.loads((RESULTS/'metrics.json').read_text())
        with np.load(RESULTS/'trace.npz') as log:
            q = log['q']
            self.assertTrue(np.isfinite(q).all())
            self.assertLess(float(np.max(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1))),.06)
            np.testing.assert_allclose(q[0,:2], START[:2])
            self.assertLess(np.linalg.norm(q[-1,:2]-START[:2]),.4)
            self.assertFalse(log['roof_hit'].any() or log['wall_hit'].any() or log['body_hit'].any())
            self.assertTrue(stats['ascent_verified'])
            arrival = round(stats['landing_s']/float(log['dt']))
            support = log['support'][:arrival+1]
            self.assertTrue(support.any(axis=0).all())
            self.assertTrue((np.diff(support.any(axis=2).argmax(axis=0))>0).all())
            self.assertAlmostEqual(float(log['ground'][arrival]),6*RISER)
            self.assertEqual(len(log['cmd']), len(q)-1)
            self.assertTrue(log['goals'][-1,3])
            self.assertGreater(float(log['drop'].max()),.04)

    def test_incremental_grid_and_cloud(self):
        ss = Surfaces(build())
        with np.load(RESULTS/'trace.npz') as log, np.load(RESULTS/'map.npz') as final:
            self.assertTrue((np.diff(log['scan_ticks'])>0).all())
            self.assertTrue((np.diff(log['npoints'])>=0).all())
            height = log['height']
            mask = np.isfinite(height)
            self.assertFalse((mask[:-1] & ~mask[1:]).any())
            np.testing.assert_allclose(mask[:,ss.walkable].mean(axis=1),log['coverage'])
            self.assertLess(log['coverage'][0],.2)
            self.assertGreater(log['coverage'][-1],.98)
            for name in ['height','wall','roof']:
                np.testing.assert_array_equal(log[name][-1],final[name])
            for i in range(6):
                x = int((EDGE+(i+.5)*TREAD)*10)
                self.assertAlmostEqual(float(height[-1,22,x]),(i+1)*RISER,places=5)
            _, stride = points(RESULTS/'cloud.ply',int(log['npoints'][-1]))
            self.assertEqual(stride,1)

    def test_frontier_goals_are_observation_driven(self):
        with np.load(RESULTS/'trace.npz') as log:
            pilot = Pilot('frontier')
            pilot.stairs = False
            t,x,y,_ = log['goals'][0]
            q = log['q'][round(t/float(log['dt']))]
            idx = np.searchsorted(log['scan_ticks'],round(t/float(log['dt'])),side='right')-1
            r = np.empty(9)
            mj.mju_quat2Mat(r,q[3:7])
            heading = np.arctan2(r[3], r[0])
            pilot.explore(t,q[:2],heading,log['height'][idx],log['wall'][idx])
            np.testing.assert_allclose(pilot.target,[x,y])

    def test_comparison_and_perturbed_starts(self):
        with (RESULTS/'trials.csv').open() as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows),40)
        for summary in json.loads((RESULTS/'summary.json').read_text()):
            group = [r for r in rows if r['policy']==summary['policy'] and r['mode']==summary['mode']]
            self.assertEqual(sorted(int(r['seed']) for r in group),list(range(51,61)))
            self.assertEqual(sum(r['result']=='returned' for r in group),summary['returned'])
            self.assertEqual(sum(r['result']=='fall' for r in group),summary['falls'])
            for col, stat in [('coverage','final_coverage'),('coverage_60s','coverage_60s')]:
                self.assertAlmostEqual(np.mean([float(r[col]) for r in group]),summary[stat],delta=1e-6)
        with (RESULTS/'climb.csv').open() as fp:
            stair = list(csv.DictReader(fp))
        self.assertEqual(len(stair),50)
        self.assertTrue(all(int(r['supported_steps'])==6 for r in stair if r['success']=='1'))
        self.assertEqual(sum(int(r['success']) for r in stair if float(r['riser_m'])==RISER),10)


if __name__ == '__main__':
    unittest.main()
