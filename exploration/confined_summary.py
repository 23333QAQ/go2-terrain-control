"""Validate matched trials and measure roof crossings offline from 50 Hz poses."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .confined import roofs
from .confined_run import MODES


def low_crossings(seed, q):
    """Cross between opposite open sides of one level low gate, base centre only.

    Gate 0 has solid abutments on its north and south edges.
    The other four level low gates span east-west abutments.
    """
    counts = {}
    for i, (x0, y0, x1, y1, a, b, _) in enumerate(roofs(seed)):
        if a != b or not .31 <= a < .40:
            continue
        axis = 0 if i == 0 else 1
        x, y = q[:, 0], q[:, 1]
        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        transitions = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        count = 0
        for start, end in transitions.reshape(-1, 2):
            if start == 0 or end == len(q):
                continue
            u, v = q[[start-1, end], axis]
            if min(u, v) < (x0, y0)[axis] and max(u, v) >= (x1, y1)[axis]:
                count += 1
        counts[i] = count
    return counts


def summarize(root, destination):
    seeds = sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    if not seeds:
        raise ValueError('Expected <seed>/<mode> trial folders')
    rows = []
    for seed in seeds:
        for mode in MODES:
            folder = root / str(seed) / mode
            r = json.loads((folder / 'metrics.json').read_text())
            if (r['seed'], r['mode'], r['scene']) != (seed, mode, 'confined'):
                raise ValueError(f'Inconsistent trial in {folder}')
            with np.load(folder / 'trace.npz', allow_pickle=False) as data:
                q = data['q50']
                if (not np.isfinite(q).all() or len(q) != r['control_steps']+1
                        or abs(data['coverage'][-1]-r['reachable_coverage']) > 1e-8
                        or data['roof_contact'][-1] != r['roof_ticks']
                        or not np.allclose(q[-1], data['q'][-1])
                        or np.any(~np.isnan(data['headroom'][data['grid'] != 1]))):
                    raise ValueError(f'Inconsistent trace in {folder}')
                counts = low_crossings(seed, q)
            fields = ('seed mode status budget_s elapsed_s travel_m peak_tilt_deg home_error_m '
                      'reachable_cells covered_cells reachable_coverage mean_coverage first_90_s '
                      'first_95_s first_99_s contact_ticks roof_ticks duck_s under_roof_s low_roof_s '
                      'min_gap_m work_j ppo_fraction')
            row = {k: r[k] for k in fields.split()}
            row.update(terrain_lift=r.get('terrain_lift', False), low_gates=len(counts),
                       gates_used=sum(n > 0 for n in counts.values()), crossings=sum(counts.values()))
            rows.append(row)
    if len({(r['budget_s'], r['terrain_lift'], r['reachable_cells']) for r in rows}) != 1:
        raise ValueError('Unpaired budgets, lift settings or areas')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        runs = [r for r in rows if r['mode'] == mode]
        print(mode, 'returned', sum(r['status']=='returned' for r in runs),
              'mean map coverage', f"{mean(r['reachable_coverage'] for r in runs):.2%}",
              'roof contacts (runs)', sum(r['roof_ticks']>0 for r in runs),
              'low passages', sum(r['crossings'] for r in runs))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    summarize(args.root, args.out)
