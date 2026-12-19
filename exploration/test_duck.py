"""Six-metre MuJoCo corridor test for the clearance-aware stance reference."""
import csv
import itertools
import math
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import world
from .duck import DuckWalker, RATE, MAX_DROP
from .policy import PolicyWalker, STANCE
from .run import pose_of
from .surface import Surface
from .walk import DT


def corridor(gap=.32, relief=.02):
    root = world.model_root(False)
    body = root.find('worldbody')
    # A 2 m long roof from x=4 to 6, above alternating half/full height pads.
    ET.SubElement(body, 'geom', name='roof', type='box', group='0',
                  pos=f'5 2 {gap + relief + .05}', size='1 1 .05')
    if relief:
        for n in range(11):
            top = relief * (1 if n % 2 else .5)
            ET.SubElement(body, 'geom', type='box', group='5',
                          pos=f'{3.2 + .36*n} 2 {top - .04}', size='.17 1 .04')
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d, Surface(m, d)


def crossing(controller, gap=.32, relief=.02, speed=.42):
    """Return 50 Hz records, including counts from all 400 Hz physics ticks."""
    m, d, ground = corridor(gap, relief)
    roof = m.geom('roof').id
    walker = controller(m, d, ground, 2., 2.)
    physics = mj.mj_step
    touches = 0

    def monitored_step(model, data):
        nonlocal touches
        physics(model, data)
        touches += int(roof in data.contact.geom)

    samples = []
    walker.physics_step = monitored_step
    for i in range(round(30/DT)):
        if i % 10 == 0:
            x, y, yaw = pose_of(d)
            turn = np.clip(-2.1*(yaw + .8*(y-2)), -.65, .65)
            if isinstance(walker, DuckWalker):
                walker.set_clearance(gap if 3 <= x <= 6.55 else math.inf)
        walker.step(speed, turn)
        tilt = math.degrees(math.acos(np.clip(1-2*np.dot(
            d.qpos[4:6], d.qpos[4:6]), -1, 1)))
        samples.append((d.time, *d.qpos[:3], tilt, walker.stance, touches))
        if d.qpos[0] >= 8 or d.qpos[2] < .14 or tilt > 40:
            break
    return np.array(samples)


class DuckTests(unittest.TestCase):
    def test_open_sky_matches_original(self):
        m, d, ground = corridor()
        regular = PolicyWalker(m, d, ground)
        duck = DuckWalker(m, mj.MjData(m), ground)
        duck.set_clearance(math.inf)
        for _ in range(50):
            regular.step(.42, .1)
            duck.step(.42, .1)
        np.testing.assert_array_equal(d.qpos, duck.d.qpos)

    def test_underpass_and_recovery(self):
        self.assertGreater(crossing(PolicyWalker)[-1, 6], 0)
        t, x, y, z, tilt, stance, contacts = crossing(DuckWalker).T
        self.assertGreaterEqual(x[-1], 8.)
        self.assertLess(np.abs(y-2).max(), .2)
        self.assertLess(tilt.max(), 15.)
        self.assertEqual(contacts[-1], 0)
        self.assertLessEqual(np.max(abs(np.diff(stance))), RATE*DT + 1e-9)
        self.assertAlmostEqual(stance.min(), STANCE-MAX_DROP)
        self.assertAlmostEqual(stance[-1], STANCE)
        self.assertLess(z[(x >= 4) & (x <= 6)].mean(), z[-1] - .04)


def benchmark(stream):
    """Emit one deterministic run per configuration, always paired by input."""
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(('controller', 'gap', 'relief', 'speed', 'x_end', 'max_deviation',
                     'min_z', 'max_tilt_deg', 'hits_400hz', 'elapsed_s', 'reached', 'safe'))
    cases = itertools.product((.31, .32, .33), (0, .01, .02, .03), (.42, .32, .20))
    for gap, relief, speed in cases:
        for ctrl in (PolicyWalker, DuckWalker):
            t, x, y, z, tilt, _, hits = crossing(ctrl, gap, relief, speed).T
            offset = abs(y-2).max()
            reached = x[-1] >= 8
            safe = reached and hits[-1] == 0 and tilt.max() <= 40 and z.min() >= .14 and offset < .55
            writer.writerow((ctrl.__name__, gap, relief, speed, round(x[-1], 3), round(offset, 3),
                             round(z.min(), 3), round(tilt.max(), 2), int(hits[-1]),
                             round(t[-1], 2), int(reached), int(safe)))


if __name__ == '__main__':
    benchmark(sys.stdout)
