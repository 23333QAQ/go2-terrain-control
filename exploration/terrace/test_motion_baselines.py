"""Audit the paired motion controls and replay one short MuJoCo crossing."""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from experiment import NAMES
from ..policy import Actor, ADAPTED
from . import motion_baselines as motion
from .control import CHECKPOINT
from .scene import START, STEPS, Surfaces

RESULTS = Path(__file__).resolve().parents[2]/'results/yaoqi/terrace/motion_baselines'


class MotionBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (RESULTS/'trials.csv').open(newline='') as handle:
            cls.rows = list(csv.DictReader(handle))

    def test_all_160_conditions_are_paired(self):
        methods = ('high', 'low', 'rule', 'learned', 'guarded', 'legacy')
        self.assertCountEqual(motion.METHODS, methods)
        self.assertCountEqual(motion.RISE_CM, (0., 7.5, 9., 10.))
        self.assertCountEqual(motion.GAP_CM, (0., 37., 35.4, 34.))
        self.assertEqual(len(set(motion.OFFSETS)), 10)
        expected = Counter(product(methods, motion.RISE_CM, motion.GAP_CM, range(10)))
        course = {(False, False): 'flat', (False, True): 'beam',
                  (True, False): 'stairs', (True, True): 'mixed'}
        actual = Counter()
        for r in self.rows:
            rise, gap, start = float(r['riser_cm']), float(r['clearance_cm']), int(r['start_id'])
            actual[r['method'], rise, gap, start] += 1
            self.assertEqual(r['course'], course[bool(rise), bool(gap)])
            pose = [float(r[k]) for k in ('start_x', 'start_y', 'yaw')]
            np.testing.assert_allclose(pose, np.add(START, motion.OFFSETS[start]), atol=1e-10)
        self.assertEqual(len(self.rows), 960)
        self.assertEqual(actual, expected)

    def test_outcomes_and_summary(self):
        archived = json.loads((RESULTS/'summary.json').read_text())
        self.assertEqual(motion.summarize(self.rows), archived)
        for course, n in [('flat', 10), ('stairs', 30), ('beam', 30), ('mixed', 90)]:
            for method in motion.METHODS:
                group = [r for r in self.rows if r['course'] == course and r['method'] == method]
                outcomes = Counter(r['result'] for r in group)
                self.assertEqual(archived[course][method], dict(outcomes, n=n))
        for r in self.rows:
            self.assertEqual(int(r['success']), int(r['result'] == 'success'))
            self.assertTrue(0 <= float(r['drop_cm']) <= 8)
            self.assertTrue(0 < float(r['time_s']) <= 30)
            if r['method'] in ('high', 'low'):
                self.assertEqual(float(r['drop_cm']), 0. if r['method'] == 'high' else 6.)
            if r['result'] == 'success':
                self.assertGreaterEqual(float(r['progress_m']), 6.)
                self.assertLessEqual(float(r['tilt_deg']), 40.)
                self.assertEqual(int(r['steps']), 6 if float(r['riser_cm']) else 0)
                self.assertEqual(int(r['entered_beam']), int(float(r['clearance_cm']) > 0))
            if r['result'] == 'timeout':
                self.assertEqual(float(r['time_s']), 30.)
            if r['result'] == 'roof_contact':
                self.assertGreater(float(r['clearance_cm']), 0.)

    def test_height_selection_on_identical_observations(self):
        model = motion.lane(0., 0.)
        surface = Surfaces(model)
        obs = np.linspace(-1., 1., 106, dtype=np.float32)
        obs[80:105] = .12
        obs[103] = .53  # Peak is inside the probe range, excluding current drop.
        frozen = Actor(CHECKPOINT)
        learned = frozen(obs)
        override = {'high': 0., 'low': .75, 'rule': .53}
        for method in motion.METHODS:
            # Inspect the actual actor wired into trial(), before trajectories diverge.
            with patch.object(motion, 'TIMEOUT', motion.DT), patch.object(
                    motion.Walker, 'step', autospec=True) as step:
                motion.trial(model, surface, 0., 0., method, 0)
            walker = step.call_args.args[0]
            self.assertEqual(walker.guarded, method == 'guarded')
            if method == 'legacy':
                self.assertEqual(walker.policy, 'rule')
                np.testing.assert_allclose(walker.actor(obs[:80]), Actor(ADAPTED)(obs[:80]))
            else:
                self.assertEqual(walker.policy, 'fig3')
                actor = walker.actor.actor if method in override else walker.actor
                self.assertEqual(len(actor.layers), len(frozen.layers))
                for (w, b), (w0, b0) in zip(actor.layers, frozen.layers):
                    np.testing.assert_array_equal(w, w0)
                    np.testing.assert_array_equal(b, b0)
                action = walker.actor(obs)
                np.testing.assert_allclose(action[:12], learned[:12])
                self.assertAlmostEqual(float(action[12]), override.get(method, learned[12]))

    def test_only_tread_top_contacts_count(self):
        def hit(geoms, normal, z):
            return SimpleNamespace(geom=geoms, frame=normal, pos=(0., 0., z))

        contacts = [
            hit((1, 10), (1., 0., 0.), .09),   # vertical face
            hit((2, 11), (0., 0., 1.), .09),   # wrong height for the second tread
            hit((3, 99), (0., 0., 1.), .27),   # not a foot
            hit((12, 3), (0., 0., -1.), .27),  # foot listed first
        ]
        _, _, _, support = motion.contact_frame(
            None, SimpleNamespace(contact=contacts), SimpleNamespace(contacts=[]),
            {10: 0, 11: 1, 12: 2}, {1: 0, 2: 1, 3: 2}, .09)
        self.assertEqual(np.argwhere(support).tolist(), [[2, 2]])

    def test_real_mixed_crossing(self):
        # Check physical invariants, not a golden trajectory or exact elapsed time.
        rise, gap = .075, .37
        model = motion.lane(rise, gap)
        trace = []
        row = motion.trial(model, Surfaces(model), 7.5, 37., 'learned', 0, trace)
        self.assertEqual(row['result'], 'success')
        q = np.asarray(trace)
        self.assertTrue(np.isfinite(q).all())
        self.assertAlmostEqual((len(q)-1)*motion.DT, row['time_s'])
        self.assertLess(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).max(), .06)
        self.assertGreaterEqual(q[-1, 0]-q[0, 0], 6.)
        self.assertTrue(np.any((q[:, 0] >= motion.BEAM[0]) & (q[:, 0] <= motion.BEAM[1])))
        beam = model.geom('beam')
        self.assertAlmostEqual(beam.pos[2]-beam.size[2], STEPS*rise+gap)

        # Rebuild contacts from recorded poses independently of trial's support flags.
        d = mj.MjData(model)
        feet = {model.geom(name).id for name in NAMES}
        treads = {model.geom(f'tread_{i}').id: i for i in range(1, STEPS+1)}
        first = {}
        for tick, pose in enumerate(q):
            d.qpos[:] = pose
            mj.mj_forward(model, d)
            for c in d.contact:
                a, b = c.geom
                if a in feet:
                    a, b = b, a
                if b in feet and a in treads and abs(c.frame[2]) > .92:
                    i = treads[a]
                    if abs(c.pos[2] - i*rise) < .01:
                        first.setdefault(i, tick)
        self.assertEqual(list(first), list(range(1, STEPS+1)))
        self.assertTrue(np.all(np.diff(list(first.values())) > 0))
        self.assertEqual(row['steps'], len(first))


if __name__ == '__main__':
    unittest.main()
