"""Paired frontier exploration on ETH-style WFC tiles with real ceiling collisions."""
import argparse
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from . import confined
from .duck import DuckWalker, FULL_HEIGHT
from .mapping import RES, FREE, WALL
from .planner import Explorer
from .policy import PolicyWalker
from .risk import RiskExplorer
from .rough_run import simulate
from .walk import DT

MODES = ('planar', 'terrain', 'cautious', 'adaptive')
MIN_GAP = .31


def gaps(model, data, height):
    """Static sensor cache, not available directly to navigation.

    Vertical rays from above the floor, below every possible roof, intersect
    the same solids that collide with the robot. Group 1 is roofs and floor.
    """
    group = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    arr = np.full(height.centres.shape, np.inf, np.float32)
    origin, up = np.array([0., 0., .15]), np.array([0., 0., 1.])
    for row, line in enumerate(arr):
        origin[1] = (row+.5)*RES
        for col in range(len(line)):
            origin[0] = (col+.5)*RES
            d = mj.mj_ray(model, data, origin, up, group, True, -1, None, None)
            if d >= 0:
                line[col] = d + origin[2] - height.centres[row, col]
    return arr


def nearby(clearance, pose):
    """Ignore unseen cells. Cover the body, yawing tail and 1 m of approach."""
    x, y, yaw = pose
    i, j = int(y/RES), int(x/RES)
    a, b = max(0, i-12), max(0, j-12)
    patch = clearance[a:i+13, b:j+13]
    dy = (np.arange(patch.shape[0])[:, None]+a+.5)*RES-y
    dx = (np.arange(patch.shape[1])+b+.5)*RES-x
    c, s = math.cos(yaw), math.sin(yaw)
    fwd, left = dx*c+dy*s, dy*c-dx*s
    roi = ((fwd >= -.6) & (fwd <= 1.05) & (abs(left) <= .38)) | (dx**2+dy**2 < .56**2)
    return float(np.fmin.reduce(patch[roi], initial=np.inf))


class Trial:
    """Separate the horizontal map, the visible ceiling layer and the motion mask."""
    def __init__(self, mode, terrain_lift=True):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.terrain_lift = terrain_lift
        self.roof_ticks = self.duck_ticks = 0
        self.roof_hit = False

    def setup(self, m, d, height, trace):
        adaptive = self.mode == 'adaptive'
        self.walker = (DuckWalker if adaptive else PolicyWalker)(m, d, height, *confined.START)
        self.nav = (Explorer('gain', confined.START) if self.mode == 'planar'
                    else RiskExplorer(confined.START))
        self.sensor = gaps(m, d, height)
        self.roofs = np.array([(m.geom(i).name or '').startswith('roof_') for i in range(m.ngeom)])
        self.walker.physics_step = self.physics_step
        self.walker.terrain_lift = self.terrain_lift
        trace.update(stance=[], clearance=[], roof_contact=[])
        self.trace = trace
        return self.walker, self.nav

    def physics_step(self, m, d):
        mj.mj_step(m, d)
        if d.ncon and self.roofs[d.contact.geom].any():
            self.roof_hit = True

    def tick(self):
        self.roof_ticks += int(self.roof_hit)
        self.roof_hit = False
        self.duck_ticks += int(self.walker.stance < .265)

    def observe(self, grid, pose):
        measured = np.where(grid == FREE, self.sensor, np.nan)
        gap = nearby(measured, pose)
        self.trace['headroom'] = measured
        self.trace['clearance'].append(gap)
        self.trace['stance'].append(self.walker.stance)
        self.trace['roof_contact'].append(self.roof_ticks)
        if self.mode == 'adaptive':
            self.walker.set_clearance(gap)
        if self.mode in ('planar', 'terrain'):
            return grid
        threshold = MIN_GAP if self.mode == 'adaptive' else FULL_HEIGHT
        return np.where(measured < threshold, WALL, grid).astype(grid.dtype)

    def finish(self, score):
        # Offline only. Count roof footprints actually visited by the base,
        # separately from time spent preparing to duck on the approach.
        xy = np.asarray(self.trace['q50'])[:, :2]
        ix, iy = np.floor(xy/RES).astype(int).T
        gap = self.sensor[iy, ix]
        under = np.isfinite(gap)
        low = gap < FULL_HEIGHT
        score.update(scene='confined', terrain_lift=self.terrain_lift, roof_ticks=self.roof_ticks,
                     duck_s=round(self.duck_ticks*DT, 2),
                     under_roof_s=round(int(under[1:].sum())*DT, 2),
                     low_roof_s=round(int(low[1:].sum())*DT, 2),
                     min_gap_m=round(float(gap.min()), 4) if under.any() else None)
        score.pop('scale')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=301)
    parser.add_argument('--budget', type=int, default=1500)
    parser.add_argument('--out', type=Path, default=Path('runs/yaoqi/confined/trials'))
    parser.add_argument('--fixed-lift', action='store_true', help='Original 71 mm swing template')
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='adaptive')
    args = parser.parse_args()
    for mode in MODES if args.mode == 'all' else (args.mode,):
        simulate(args.seed, mode, args.budget, args.out, trial=Trial(mode, not args.fixed_lift))
