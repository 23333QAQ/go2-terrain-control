"""Validate the published scenes, frozen splits, body trajectories and metrics on CPU."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .physics import footprint

ASSETS = Path(__file__).resolve().parents[2] / 'results/yaoqi/fig3'


def records(name):
    return [json.loads(line) for line in (ASSETS/name).read_text().splitlines()]


class Fig3Tests(unittest.TestCase):
    def test_terrain_and_splits(self):
        for scene in range(13):
            folder = ASSETS/'scenes'/str(scene)
            manifest = json.loads((folder/'manifest.json').read_text())
            self.assertEqual(manifest['seed'], 31041+scene)
            np.testing.assert_array_equal(np.sort(np.load(folder/'wave_order.npy').ravel()), np.arange(400))
            names = np.load(folder/'names.npy')
            self.assertEqual(names.shape, (20,20))
            self.assertEqual(np.char.startswith(names, 'stair').sum(), manifest['stair'])
            with np.load(folder/'solids.npz') as solids:
                self.assertEqual(solids['fields'].shape, (manifest['fields'],101,101))
                self.assertEqual(manifest['fields'], manifest.get('ramp',0)+manifest.get('perlin',0))
                self.assertEqual(len(solids['roofs']), manifest['overhangs'])
                np.testing.assert_allclose(np.linalg.norm(solids['roofs'][:,6:], axis=1), 1, atol=1e-7)
                for key in ('boxes','roofs'):
                    self.assertTrue((solids[key][:,3:6]>0).all())
                self.assertTrue(all(np.isfinite(x).all() for x in solids.values()))
            routes = np.loadtxt(ASSETS/f'data/{scene}.txt')
            np.testing.assert_array_equal(np.bincount(routes[:,4].astype(int)), [128 if scene<8 else 32]*3)
            self.assertTrue(((routes[:,3]>=2.6)&(routes[:,3]<=3.2)).all())

    def test_rotated_ceiling_and_stair(self):
        # The cell at (10, 10) is centred on the tilted slab. Its underside is
        # lower than the centre by half-thickness / cos(angle).
        angle = np.pi/4
        floor = np.full((30,30), .1)
        top = np.full_like(floor, 100.)
        footprint(floor,np.array([.21,.21,.2,.10,.10,.04]),True)
        footprint(top,np.array([.21,.21,.7,.12,.12,.03,np.cos(angle/2),0,np.sin(angle/2),0]),False)
        self.assertAlmostEqual(floor[10,10], .24)
        self.assertAlmostEqual(top[10,10], .7-.03/np.cos(angle))
        self.assertEqual(top[0,0],100.)
        self.assertEqual(floor[0,0],.1)

    def test_model_selection(self):
        for prefix in ('','stairs/'):
            val = records(prefix+'logs/validation.jsonl')
            self.assertEqual({v['scene'] for v in val},{8})
            selected = max(val, key=lambda v: (v['reached'],v['mean_progress']))
            self.assertEqual(selected, json.loads((ASSETS/prefix/'logs/best.json').read_text()))
        with np.load(ASSETS/'checkpoints/fig3_actor.npz') as actor:
            self.assertEqual(actor['0.weight'].shape,(256,106))
            self.assertEqual(actor['6.weight'].shape,(13,64))
            self.assertTrue(all(np.isfinite(x).all() for x in actor.values()))

    def test_first_test_scene_replay(self):
        with np.load(ASSETS/'test/replay.npz', allow_pickle=False) as replay:
            routes = np.loadtxt(ASSETS/'data/9.txt')
            np.testing.assert_allclose(replay['routes'],routes)
            self.assertEqual(int(replay['scene']),9)
            for tag in ('initial','rule','best'):
                ticks = replay[tag+'_ticks']
                end = replay[tag+'_terminal']
                q = replay[tag+'_q']
                self.assertTrue(((ticks>0)&(ticks<=500)).all())
                valid = np.arange(q.shape[1])[None,:] <= ticks[:,None]
                self.assertTrue(np.isfinite(q[valid]).all() and np.isnan(q[~valid]).all())
                np.testing.assert_allclose(q[:,0,:2],routes[:,:2])
                np.testing.assert_array_equal(ticks,end[:,8])
                xy = q[np.arange(len(ticks)),ticks,:2]-routes[:,:2]
                c,s = np.cos(routes[:,2]), np.sin(routes[:,2])
                along = xy[:,0]*c+xy[:,1]*s
                across = xy[:,1]*c-xy[:,0]*s
                np.testing.assert_allclose(along,end[:,12],atol=1e-6)
                ok = end[:,2].astype(bool)
                self.assertTrue(((along[ok]>=routes[ok,3])&(abs(across[ok])<=.30)).all())
                self.assertFalse(end[ok,10:12].any())

    def test_every_trial_in_summary(self):
        with (ASSETS/'trials.csv').open() as f:
            rows = list(csv.DictReader(f))
        scores = records('logs/test.jsonl')+records('logs/extra.jsonl')
        self.assertEqual(len(rows), 4*3*96)
        self.assertEqual({(s['scene'],s['tag']) for s in scores},
                         {(i,t) for i in range(9,13) for t in ('initial','rule','best')})
        for result in scores:
            samples = [x for x in rows if int(x['scene'])==result['scene'] and x['actor']==result['tag']]
            self.assertEqual(sorted(int(x['route']) for x in samples), list(range(96)))
            for level, summary in [(None,result),*result['by_level'].items()]:
                part = [x for x in samples if level is None or x['level']==level]
                self.assertEqual(summary['n'], len(part))
                for label, column in [('reached','success'),('roof_hits','roof_contact'),('falls','fall')]:
                    self.assertEqual(summary[label], sum(int(x[column]) for x in part))

    def test_route_labels_versus_recorded_ground(self):
        profiles = {s: np.genfromtxt(ASSETS/f'data/{s}_profile.csv', delimiter=',', names=True)
                    for s in range(9,13)}
        with (ASSETS/'trials.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['actor']=='best']
        uphill, low = [], []
        for row in rows:
            p = profiles[int(row['scene'])][int(row['route'])]
            self.assertEqual(int(p['level']), int(row['level']))
            if p['level']==2 and p['end_z']-p['start_z']>=.20-1e-6:
                uphill.append(row)
            if p['level']==1 and int(row['success']):
                low.append(row)
        arrived = [r for r in uphill if int(r['success'])]
        self.assertEqual((len(uphill),len(arrived)),(54,3))
        self.assertEqual(sum(float(r['base_ground_rise_m'])>=.20 for r in arrived),2)
        self.assertEqual(len(low),118)
        self.assertEqual(sum(float(r['min_base_clearance_m'] or 'inf')<.38 for r in low),113)


if __name__ == '__main__':
    unittest.main()
