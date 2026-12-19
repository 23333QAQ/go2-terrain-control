"""Build an offline single-map dashboard from completed exploration runs."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

def modes(folder):
    """Include the utility frontier only when its matching run is complete."""
    have_utility = all((folder / 'utility' / name).is_file()
                       for name in ('trace.npz', 'metrics.json'))
    return (('reactive', 'nearest', 'utility', 'gain') if have_utility
            else ('reactive', 'nearest', 'gain'))


def encode(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


def read_mode(folder, seed, mode):
    scores = json.loads((folder / 'metrics.json').read_text())
    if (scores['mode'], scores['seed']) != (mode, seed):
        raise ValueError(f'Unexpected trial in {folder}')
    with np.load(folder / 'trace.npz', allow_pickle=False) as data:
        times = data['time']
        trajectory = np.column_stack((
            times, data['pose'], data['goal'], data['phase'], data['distance'],
            data['coverage'], data['offsets'][1:],
        ))
        rows, cols = data['grid'].shape
        cells, values = data['cells'], data['values']
        if (times[0] != 0 or np.any(np.diff(times) <= 0) or
                abs(times[-1] - scores['elapsed_s']) > .01 or
                abs(trajectory[-1, 8] - scores['reachable_coverage']) > 1e-6):
            raise ValueError(f'Invalid timestamps or coverage in {folder}')
        if (not np.isfinite(trajectory).all() or np.any(np.diff(data['offsets']) < 0)
                or data['offsets'][0] != 0 or trajectory[-1, 9] != len(cells)
                or len(values) != len(cells) or not np.isin(values, [0, 1, 2]).all()
                or np.any((cells < 0) | (cells >= rows * cols))):
            raise ValueError(f'Invalid map deltas in {folder}')
        # Retain every 5 Hz observation. Each edit occupies three bytes:
        # unsigned little-endian (flat cell index << 2) | new occupancy.
        if rows * cols > 2**22:
            raise ValueError('Map exceeds 22-bit cell index')
        edits = ((cells.astype(np.uint32) << 2) | values.astype(np.uint32)).astype('<u4')
        deltas = encode(edits.view('u1').reshape(-1, 4)[:, :3])
        # Store one in every 15 beams for the visual overlay only.
        beams = data['ranges'][:, ::15]
        if data['ranges'].shape[1] % 15 or not np.isfinite(beams).all():
            raise ValueError(f'Unexpected laser measurements in {folder}')
        ranges = encode(np.rint(beams * 40).clip(0, 255).astype(np.uint8))
        # Deciseconds, centimetres, milliradians, and millionths of coverage.
        scale = [10, 100, 100, 1000, 100, 100, 1, 100, 1_000_000, 1]
        frames = np.rint(trajectory * scale).astype(np.int64).tolist()
        return dict(scores=scores, rows=rows, cols=cols, frames=frames,
                    edits=deltas, rays=ranges, beams=beams.shape[1])


def build(out, seed):
    """Write only index.html. Source NPZ and metrics files remain unchanged."""
    root = Path(out)
    runs = [read_mode(root / str(seed) / mode, seed, mode) for mode in modes(root / str(seed))]
    dims = {(r['rows'], r['cols'], *(r['scores'][k] for k in (
        'budget_s', 'width_m', 'height_m', 'reachable_cells'))) for r in runs}
    if len(dims) != 1:
        raise ValueError('Trials must use the same floor, cell size and time budget')
    payload = json.dumps(runs, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    target = root / 'index.html'
    target.write_text(template.replace('__GO2_DATA__', payload), encoding='utf-8')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/benchmark'))
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    path = build(args.out, args.seed)
    print(f'{path} · {path.stat().st_size:,} bytes')
