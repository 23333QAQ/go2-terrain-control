"""Closed loop MuJoCo runs. Score the trace only after the controller stops."""
import argparse
import json
import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from . import world
from .mapping import Mapper, RES, FREE, scan
from .planner import Reactive, Explorer
from .walk import Walker, DT
from .score import evaluate, reachable_mask

MODES = ('reactive', 'nearest', 'utility', 'gain')
SCAN_STEPS = 10


def pose_of(d):
    w, x, y, z = d.qpos[3:7]
    return np.array([*d.qpos[:2], math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))])


def assess(folder, seed, mode, mapper, trace, nav, budget, reason, peak, contacts, boxes=None):
    """Hold final map constant for early finishers at each common time limit."""
    if boxes is None:
        boxes = world.obstacles(seed)
    shape = mapper.grid.shape
    mask = reachable_mask(shape, boxes, world.START, RES).ravel()
    score = evaluate(mapper.grid, boxes, world.START, RES)
    assert mask.sum() == score['reachable_cells']
    elapsed = np.array(trace['time'])
    q = np.array(trace['q'])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))]
    offsets = np.cumsum([0] + [len(c) for c in trace['changes']])
    cells = np.concatenate(trace['changes'])
    values = np.concatenate(trace['values'])
    covered = np.zeros(mask.shape, bool)
    history = []
    for a,b in zip(offsets[:-1], offsets[1:]):
        idx = cells[a:b]
        covered[idx] = mask[idx] & (values[a:b] == FREE)
        history.append(int(covered.sum()))
    coverage = np.array(history)/mask.sum()
    assert abs(coverage[-1]-score['reachable_coverage']) < 1e-9
    trace_data = {k:np.asarray(v) for k,v in trace.items() if k not in ('changes','values')}
    np.savez_compressed(folder/'trace.npz', **trace_data, distance=distance, coverage=coverage,
                        offsets=offsets, cells=cells, values=values,
                        grid=mapper.grid, goals=np.array(nav.memory).reshape(-1,4))
    mapper.save(folder)
    def at(t):
        return min(int(np.searchsorted(elapsed,t)), len(coverage)-1)
    def reached(p):
        idx = np.flatnonzero(coverage >= p)
        return round(float(elapsed[idx[0]]), 2) if len(idx) else None
    # Time integral of coverage, normalized by identical budget for all runs.
    mean_coverage = (np.trapezoid(coverage, elapsed) + (budget-elapsed[-1])*coverage[-1]) / budget
    score.update(mean_coverage=float(mean_coverage), seed=seed, mode=mode, budget_s=budget, status=reason,
                 width_m=world.WIDTH, height_m=world.HEIGHT,
                 elapsed_s=round(float(elapsed[-1]),2), travel_m=round(float(distance[-1]),2),
                 home_error_m=round(float(np.linalg.norm(q[-1,:2]-world.START)),3),
                 peak_tilt_deg=round(math.degrees(peak),2), contact_ticks=contacts,
                 first_90_s=reached(.90), first_95_s=reached(.95), first_99_s=reached(.99),
                 travel_at={str(t):round(float(distance[at(t)]),2) for t in sorted({300,600,900,budget}) if t<=budget},
                 coverage_at={str(t):float(coverage[at(t)]) for t in sorted({300,600,900,budget}) if t<=budget})
    (folder/'metrics.json').write_text(json.dumps(score,indent=2)+'\n')
    return score


def simulate(seed, mode, budget, output):
    folder = output/str(seed)/mode
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'metrics.json').exists():
        raise FileExistsError(f'Use a new output folder. Existing results in {folder}')
    m = world.build(seed)
    d = mj.MjData(m)
    walker = Walker(m, d, *world.START)
    mapper = Mapper(world.WIDTH, world.HEIGHT)
    nav = Reactive(seed) if mode == 'reactive' else Explorer(mode, world.START)
    trace = {k:[] for k in ('time','q','pose','cmd','goal','phase','ranges','changes','values')}
    prior = mapper.grid.copy()
    reason, peak, contacts = 'budget', 0., 0
    begin = time.monotonic()
    brake = 0
    for step in range(round(budget/DT)+1):
        t = step*DT
        if step % SCAN_STEPS == 0:
            pose = pose_of(d)
            ranges = scan(m,d,pose)
            mapper.update(pose,ranges)
            v,w = nav.command(t, pose, mapper.grid, ranges)
            if nav.issue or nav.finished:
                v,w = 0.,0.
                brake += 1
            idx = np.flatnonzero(mapper.grid != prior).astype(np.int32)
            prior[:] = mapper.grid
            trace['changes'].append(idx)
            trace['values'].append(mapper.grid.ravel()[idx])
            trace['time'].append(t)
            trace['q'].append(d.qpos.copy())
            trace['pose'].append(pose)
            trace['cmd'].append((v,w))
            trace['goal'].append(nav.goal if nav.goal is not None else pose[:2])
            trace['phase'].append(2 if nav.finished else int(nav.returning))
            trace['ranges'].append(ranges.astype(np.float32))
            if step % 5000 == 0:
                print(f'{seed} {mode} t={t:.0f} x={pose[0]:.2f} y={pose[1]:.2f} '
                      f'goals={nav.goals} wall={time.monotonic()-begin:.1f}s', flush=True)
            if brake>=4:
                reason = nav.issue or 'returned'
                break
            if peak > math.radians(40) or d.qpos[2]<.14:
                reason = 'fall'
                break
            if t >= budget:
                break
        walker.step(v,w)
        peak = max(peak, math.acos(np.clip(d.xmat[1,8], -1., 1.)))
        if d.ncon and (m.geom_group[d.contact.geom] == 0).any():
            contacts += 1
        if not np.isfinite(d.qpos).all():
            raise ArithmeticError('invalid simulation state')
    score = assess(folder, seed, mode, mapper, trace, nav, budget, reason, peak, contacts)
    print(json.dumps(score),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=(*MODES,'all'), default='all')
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--budget', type=int, default=1200)
    p.add_argument('--out', type=Path, default=Path('runs/exploration'))
    args = p.parse_args()
    if args.budget<=0:
        p.error('positive time budget required')
    for seed in args.seeds:
        for mode in MODES if args.mode=='all' else [args.mode]:
            simulate(seed, mode, args.budget, args.out)
