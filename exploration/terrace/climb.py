"""Test fixed-centreline stair ascent across five risers and ten fixed starts.

Run from the repository root with python -m exploration.terrace.climb.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

import mujoco as mj
import numpy as np

from ..rough_run import _tilt
from ..run import pose_of
from .control import Walker
from .navigate import ascend
from .run import DT, contact_frame
from .scene import START, STEPS, Surfaces, build

RISERS = (.05, .075, .09, .10, .12)
# Same x, y, yaw perturbations (metres, metres, radians) at every height.
OFFSETS = (
    (0., 0., 0.), (.05, 0., 0.), (.10, 0., 0.), (-.05, 0., 0.), (-.10, 0., 0.),
    (.02, .07, .07), (-.07, -.10, -.10), (.10, .20, -.10), (0., .20, .10), (0., -.20, .10),
)
TIMEOUT = 26.  # 1300 commands at 50 Hz.
DEFAULT = Path('runs/yaoqi/terrace/control/climb.csv')


def trial(m, surfaces, riser, index):
    d = mj.MjData(m)
    start = tuple(a+b for a, b in zip(START, OFFSETS[index]))
    walker = Walker(m, d, surfaces.ground, surfaces.roof, *start, policy='fig3')
    feet = {g: j for j, g in enumerate(walker.ids)}
    steps = {m.geom(f'tread_{i+1}').id: i for i in range(STEPS)}
    touched = np.zeros((STEPS, 4), dtype=bool)
    first = [None] * STEPS
    peak = 0.
    end = round(TIMEOUT / DT)
    for k in range(end+1):
        pose = pose_of(d)
        x, y = pose[:2]
        z = float(surfaces.ground(x, y))
        tilt = _tilt(d.qpos)
        peak = max(peak, tilt)
        wall, roof, body, support = contact_frame(m, d, walker, feet, steps, riser)
        touched |= support
        for j in np.flatnonzero(support.any(axis=1)):
            if first[j] is None:
                first[j] = k

        if tilt > np.deg2rad(40) or d.qpos[2]-z < .14 or not np.isfinite(d.qpos).all():
            result = 'fall'
        elif roof or body or wall:
            result = 'roof_contact' if roof else 'body_contact' if body else 'wall_contact'
        elif x >= 7.10 and abs(y-START[1]) < .7 and z >= STEPS*riser-.01:
            if None in first:
                result = 'missing_support'
            elif first != sorted(first):
                result = 'out_of_order'
            else:
                result = 'success'
        elif k == end:
            result = 'timeout'
        else:
            walker.step(*ascend(pose))
            continue
        break

    row = dict(policy='fig3', riser_m=riser, start_id=index,
               start_x_m=start[0], start_y_m=start[1], start_yaw_rad=start[2],
               success=int(result == 'success'), result=result, elapsed_s=round(k*DT, 2),
               final_x_m=round(float(x), 4), final_y_m=round(float(y), 4),
               max_tilt_deg=round(float(np.degrees(peak)), 2),
               supported_steps=int(touched.any(axis=1).sum()))
    for i, first_tick in enumerate(first, start=1):
        row[f'feet_{i}'] = int(touched[i-1].sum())
        row[f'first_{i}_s'] = None if first_tick is None else round(first_tick*DT, 2)
    return row


def sweep(out):
    rows = []
    for riser in RISERS:
        m = build(riser=riser)
        surfaces = Surfaces(m)
        group = [trial(m, surfaces, riser, i) for i in range(len(OFFSETS))]
        rows.extend(group)
        times = [row['elapsed_s'] for row in group if row['success']]
        failures = Counter(row['result'] for row in group if not row['success'])
        elapsed = f'{median(times):.2f} s' if times else 'n/a'
        print(f'{100*riser:g} cm  {len(times)}/{len(group)}  successful median {elapsed}'
              f'  failures {dict(failures)}', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    sweep(parser.parse_args().out)
