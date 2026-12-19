"""Paired exploration on physical low rubble, with a common 50 Hz stop test."""
import argparse
import json
import math
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from . import world
from .mapping import Mapper, RES, scan
from .planner import Explorer
from .policy import PolicyWalker
from .risk import RiskExplorer
from .run import SCAN_STEPS, assess, pose_of
from .surface import Surface
from .walk import DT, Walker

MODES = ('ik', 'ik_risk', 'frozen', 'frozen_risk', 'nearest', 'utility', 'gain', 'risk', 'seam')
MAX_TILT = math.radians(40.)
MIN_HEIGHT = .14
BRAKE_STEPS = round(.6 / DT)


def _tilt(q):
    # Quaternion from the integrated state. d.xmat still refers to a substep.
    return math.acos(max(-1., min(1., 1. - 2. * (q[4] ** 2 + q[5] ** 2))))


def _contacts(d, groups, feet):
    """At most one wall event and one foot-on-rubble event per control tick."""
    wall = rough = False
    for a, b in d.contact.geom:
        if a < 0 or b < 0:
            continue
        if groups[a] == 0 or groups[b] == 0:
            wall = True
        if (a in feet and groups[b] == 5) or (b in feet and groups[a] == 5):
            rough = True
    return wall, rough


def simulate(seed, mode, budget, output, scale=1., *, trial=None):
    """Simulate a trial in output/seed/mode. Unit of scale is a height ratio."""
    if trial is not None and mode != trial.mode:
        raise ValueError('Mismatched trial mode')
    if (trial is None and mode not in MODES) or budget <= 0 or not 0 <= scale <= 1:
        raise ValueError("Unknown mode, nonpositive budget or scale outside [0, 1]")
    folder = Path(output) / str(seed) / mode
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'metrics.json').exists():
        raise FileExistsError(f'Use a new output folder. Existing results in {folder}')

    boxes = None
    if trial is not None:
        from . import confined
        m = confined.build(seed)
        boxes = confined.BLOCKS
    else:
        m = world.build(seed, rough=scale)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    height = Surface(m, d)
    mapper = Mapper(world.WIDTH, world.HEIGHT)
    prior = mapper.grid.copy()
    trace = {k: [] for k in ('time', 'q', 'pose', 'cmd', 'goal', 'phase', 'ranges',
                             'changes', 'values', 'tilt', 'work', 'ppo')}
    if trial is not None:
        walker, nav = trial.setup(m, d, height, trace)
    else:
        if mode in ('ik', 'ik_risk'):
            walker = Walker(m, d, *world.START)
        elif mode in ('frozen','frozen_risk'):
            walker = PolicyWalker(m, d, height, *world.START, frozen=True)
        else:
            walker = PolicyWalker(m, d, height, *world.START)
        if mode in ('risk', 'ik_risk','frozen_risk', 'seam'):
            nav = RiskExplorer(world.START)
        else:
            nav = Explorer(mode if mode in ('nearest','utility') else 'gain', world.START)
    limit = round(budget / DT)
    q50 = np.empty((limit + 1, m.nq))
    groups, feet = m.geom_group, set(walker.ids)
    contacts = rough_ticks = active_ticks = 0
    peak = tilt_sq = 0.
    stop = None
    reason = 'budget'
    begin = time.monotonic()
    for step in range(limit + 1):
        t = step * DT
        q50[step] = d.qpos
        tilt = _tilt(d.qpos)
        active = int(bool(getattr(walker, 'active', False)))
        if step:
            if trial is not None:
                trial.tick()
            wall, rough = _contacts(d, groups, feet)
            contacts += wall
            rough_ticks += rough
            active_ticks += active
            peak = max(peak, tilt)
            tilt_sq += tilt**2

        # Falling overrides every other outcome, even during the final stop.
        floor = 0. if trial is None else height.centres[int(d.qpos[1]/RES), int(d.qpos[0]/RES)]
        fallen = tilt > MAX_TILT or d.qpos[2] - floor < MIN_HEIGHT
        if fallen:
            reason = 'fall'
        elif stop is not None and step >= stop:
            reason = nav.issue or ('returned' if np.linalg.norm(
                d.qpos[:2]-world.START) <= .35 else 'stop_drift')
        done = reason != 'budget' or step >= limit

        if step % SCAN_STEPS == 0 or done:
            pose = pose_of(d)
            # At a fall between scans, preserve the last measurement, without
            # integrating a new view from a tilted or collapsed sensor.
            if not fallen:
                # A horizontal slice above the highest tile and below all slabs.
                ranges = scan(m, d, pose, plane_z=.17 if trial else None)
                mapper.update(pose, ranges)
            planning = mapper.grid if trial is None else trial.observe(mapper.grid, pose)
            v, w = 0., 0.
            if not done and stop is None:
                if isinstance(nav, RiskExplorer):
                    nav.observe(planning, height.observed(planning), pose,
                                height.relief(mapper.grid) if mode == "seam" else None)
                v, w = nav.command(t, pose, planning, ranges)
                if nav.issue or nav.finished:
                    v, w = 0., 0.
                    stop = step + BRAKE_STEPS
            changed = np.flatnonzero(mapper.grid != prior).astype(np.int32)
            prior[:] = mapper.grid
            trace['changes'].append(changed)
            trace['values'].append(mapper.grid.ravel()[changed])
            trace['time'].append(t)
            trace['q'].append(d.qpos.copy())
            trace['pose'].append(pose)
            trace['cmd'].append((v, w))
            trace['goal'].append(nav.goal if nav.goal is not None else pose[:2])
            trace['phase'].append(2 if nav.finished else int(nav.returning))
            trace['ranges'].append(ranges.astype(np.float32))
            trace['tilt'].append(math.degrees(tilt))
            trace['work'].append(float(walker.work))
            trace['ppo'].append(active)
            if step % 5000 == 0:
                print(f'{seed} {mode} t={t:.0f} x={pose[0]:.2f} y={pose[1]:.2f} '
                      f'goals={nav.goals} wall={time.monotonic()-begin:.1f}s', flush=True)
        if done:
            break
        walker.step(v, w)
        if not np.isfinite(d.qpos).all():
            raise ArithmeticError('invalid simulation state')

    trace['q50'] = q50[:step + 1]
    trace['elevation'] = height.observed(mapper.grid)
    score = assess(folder, seed, mode, mapper, trace, nav, budget, reason, peak, contacts, boxes=boxes)
    # Use the same planar 5 Hz trajectory as assess, before rounding to cm.
    distance = np.linalg.norm(np.diff(np.array(trace['pose'])[:, :2], axis=0), axis=1).sum()
    score.update(scale=scale, control_steps=step, tilt_rms_deg=math.degrees(math.sqrt(tilt_sq / step)),
                 work_j=float(walker.work),
                 work_j_per_m=float(walker.work / distance) if distance > 0 else None,
                 ppo_fraction=active_ticks / step, rough_fraction=rough_ticks / step,
                 recovery_ticks=getattr(walker, 'recovery_ticks', 0),
                 unpin_ticks=getattr(walker, 'unpin_ticks', 0),
                 ppo_ticks=active_ticks, rough_ticks=rough_ticks)
    if trial is not None:
        trial.finish(score)
    (folder / 'metrics.json').write_text(json.dumps(score, indent=2, allow_nan=False) + '\n')
    print(json.dumps(score), flush=True)
    return score


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/rough'))
    parser.add_argument('--seed', type=int, default=201)
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='risk')
    parser.add_argument('--budget', type=int, default=1500)
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    if args.budget <= 0 or args.seed < 0 or not 0 <= args.scale <= 1:
        parser.error('Use a positive budget, nonnegative seed and scale in [0, 1]')
    for selected in MODES if args.mode == 'all' else (args.mode,):
        simulate(args.seed, selected, args.budget, args.out, args.scale)
