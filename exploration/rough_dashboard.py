"""Generate a self-contained, interactive replay of paired rough-floor trials."""
import argparse
import json
from pathlib import Path

import numpy as np

from .dashboard import encode, read_mode

MODES = ('ik', 'frozen', 'gain', 'risk')


def load_trial(folder, seed, mode):
    """Retain the base replay's 5 Hz states and attach time-matched gait diagnostics."""
    trial = read_mode(folder, seed, mode)
    scores = trial['scores']
    for key in ('tilt_rms_deg', 'work_j', 'ppo_fraction', 'rough_fraction'):
        if not np.isfinite(scores[key]) or scores[key] < 0:
            raise ValueError(f'Invalid {key} in {folder}')
    if max(scores['ppo_fraction'], scores['rough_fraction']) > 1:
        raise ValueError(f'Expected fractions in [0,1] in {folder}')
    with np.load(folder / 'trace.npz', allow_pickle=False) as data:
        work = np.asarray(data['work'], float)
        tilt = np.asarray(data['tilt'], float)
        ppo = np.asarray(data['ppo'])
        size = len(trial['frames'])
        if (any(a.shape != (size,) for a in (work, tilt, ppo))
                or not np.isfinite(tilt).all() or not np.isfinite(work).all()
                or np.any(np.diff(work) < -1e-6) or np.any(work < 0)
                or not np.isin(ppo, (0, 1)).all()):
            raise ValueError(f'Invalid movement samples in {folder}')
        for row, w, a, active in zip(trial['frames'], work, tilt, ppo):
            row.extend([round(w), round(a*100), int(active)])
        elevation = data['elevation']
        shape = (trial['rows'], trial['cols'])
        if elevation.shape != shape or np.isinf(elevation).any():
            raise ValueError(f'Invalid measured floor in {folder}')
        # A sentinel is kept distinct from zero-height measured floor.
        mm = np.rint(elevation*1000)
        if np.any((mm < -32767) | (mm > 32767)):
            raise ValueError('Ground height out of range')
        valid = np.isfinite(mm)
        trial['low'] = int(mm[valid].min()) if valid.any() else 0
        trial['high'] = int(mm[valid].max()) if valid.any() else 0
        trial['elevation'] = encode(np.where(valid, mm, -32768).astype('<i2'))
    return trial


def build(out, seed, modes=MODES):
    root = Path(out)
    directory = root / str(seed)
    trials = []
    for mode in modes:
        folder = directory / mode
        if folder.is_dir():
            trials.append(load_trial(folder, seed, mode))
    if len(trials) != len(modes) or len(trials) not in (3,4):
        raise ValueError(f'Expected all three or four requested trials in {directory}')
    dims = {(r['rows'], r['cols'], *(r['scores'][k] for k in (
        'scale', 'budget_s', 'width_m', 'height_m', 'reachable_cells'))) for r in trials}
    if len(dims) != 1:
        raise ValueError('Trials must use the same floor, cell size and time budget')
    payload = json.dumps(trials, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    path = root / 'index.html'
    path.write_text(template.replace('__GO2_DATA__', payload), encoding='utf-8')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/rough'))
    parser.add_argument('--seed', type=int, default=221)
    parser.add_argument('--modes', nargs='+', default=MODES)
    args = parser.parse_args()
    file = build(args.out, args.seed, args.modes)
    print(f'{file} · {file.stat().st_size:,} bytes')
