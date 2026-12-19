"""Hard-course geometry, first returns, traffic behaviour and paired evaluations."""
import csv
import json
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from .benchmark import HARD_METHODS, VALIDATION_METHODS
from .hazards import Yield, cart_at
from .lidar import ELEVATIONS, Survey
from .run import simulate
from .scene import build, HARD_RISER, SHAPE, START, STEPS, Surfaces


RESULTS = Path(__file__).resolve().parents[2]/'results/yaoqi/terrace/hard'


class HardCourseTests(unittest.TestCase):
    def test_physical_geometry(self):
        m = build(hard=True)
        self.assertEqual(m.nmocap,1)
        self.assertEqual(build().nmocap,0)
        surface = Surfaces(m)
        self.assertAlmostEqual(surface.ground(7., START[1]), .54, places=6)
        self.assertEqual(STEPS*HARD_RISER,.54)
        for prefix,expected,group in [('rock_',463,5),('split_',64,0),
                                       ('overhang_',111,1),('baffle_',5,0)]:
            ids=[i for i in range(m.ngeom) if m.geom(i).name.startswith(prefix)]
            self.assertEqual(len(ids),expected)
            self.assertTrue((m.geom_group[ids]==group).all())
            self.assertTrue((m.geom_contype[ids]!=0).all())
        np.testing.assert_allclose(cart_at(0,HARD_RISER),[8.71,.59,.865])
        np.testing.assert_allclose(cart_at(24,HARD_RISER),[8.71,3.63,.865])

    def test_carrier_occludes_but_does_not_enter_static_cloud(self):
        m = build(hard=True)
        d = mj.MjData(m)
        d.qpos[:7] = [7.31,2.2,.84,1.,0.,0.,0.]
        d.mocap_pos[0] = [8.71,2.2,.865]
        mj.mj_forward(m,d)
        s=Survey(m)
        s.scan(d)
        ray = 360*int(np.flatnonzero(ELEVATIONS==0)[0])
        self.assertEqual(m.geom_group[s._ids[ray]],4)
        self.assertLess(s._dist[ray],1.)
        previous=s.traffic.copy()
        self.assertTrue(previous.any())
        d.mocap_pos[0]=cart_at(24,HARD_RISER)
        mj.mj_forward(m,d)
        s.scan(d)
        self.assertTrue(s._dist[ray]<0 or s._dist[ray]>2.)
        self.assertFalse(s.traffic[previous].any() or s.wall[previous].any())
        self.assertNotIn(4,np.unique(s.points()[1]))

    def test_guarded_braking_and_release_from_scans(self):
        pose=np.array([3.,2.,0.])
        scan=np.zeros(SHAPE,bool)
        normal,guard=Yield(),Yield(True)
        scan[6,41]=True
        for controller in normal,guard:
            controller.update(.0,pose,scan)
            self.assertFalse(controller.active(.0))
        scan[6,41]=False
        scan[9,41]=True
        for controller in normal,guard:
            controller.update(.2,pose,scan)
        self.assertTrue(guard.active(.2))
        self.assertFalse(normal.active(.2))
        self.assertGreater(guard.slow_until,.2)
        scan.fill(False)
        guard.update(.4,pose,scan)
        self.assertTrue(guard.active(.6))
        self.assertFalse(guard.active(.7))
        with self.assertRaises(ValueError):
            simulate(None,guarded=True,ignore_traffic=True,hard=True)
        with self.assertRaises(ValueError):
            simulate(None,traffic_delay=np.inf,hard=True)

    def test_paired_trials(self):
        for folder,methods,seeds in [(RESULTS,HARD_METHODS,range(61,71)),
                                      (RESULTS/'validation',VALIDATION_METHODS,range(71,91))]:
            with (folder/'trials.csv').open() as fp:
                rows=list(csv.DictReader(fp))
            self.assertEqual(len(rows),len(methods)*len(seeds))
            for seed in seeds:
                group=[r for r in rows if int(r['seed'])==seed]
                self.assertCountEqual([(r['mode'],r['policy']) for r in group],methods)
                self.assertEqual(len({(r['traffic_delay'],r['surface_cells']) for r in group}),1)
            totals=json.loads((folder/'summary.json').read_text())
            self.assertEqual(len(totals),len(methods))
            for stat in totals:
                trials=[r for r in rows if (r['mode'],r['policy'])==(stat['mode'],stat['policy'])]
                self.assertEqual(sum(r['result']=='returned' for r in trials),stat['returned'])
                self.assertEqual(sum(int(r['traffic_ticks'])>0 for r in trials),stat['traffic_contacts'])
                self.assertAlmostEqual(np.mean([float(r['coverage']) for r in trials]),
                                       stat['final_coverage'],delta=1e-6)

    def test_recorded_demo(self):
        demo=json.loads((RESULTS/'metrics.json').read_text())
        blind=json.loads((RESULTS/'ignore_traffic.json').read_text())
        self.assertEqual(demo['seed'],blind['seed'])
        self.assertEqual(demo['traffic_delay'],blind['traffic_delay'])
        self.assertEqual(demo['feet_per_step'],[4]*STEPS)
        self.assertTrue(demo['ascent_verified'])
        self.assertGreater(demo['wait_s'],0)
        self.assertEqual(demo['traffic_ticks'],0)
        self.assertEqual(demo['result'],'returned')
        self.assertEqual(blind['result'],'traffic_contact')
        self.assertEqual(blind['wait_s'],0)
        with np.load(RESULTS/'map.npz') as final:
            mask=Surfaces(build(hard=True,seed=demo['seed'])).walkable
            self.assertEqual(mask.sum(),demo['surface_cells'])
            self.assertEqual(np.isfinite(final['height'][mask]).sum(),demo['observed_cells'])
