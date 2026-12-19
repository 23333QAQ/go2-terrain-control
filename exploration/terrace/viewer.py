"""Pack scan-ordered Survey PLY and a recorded Go2 trajectory in an offline HTML file."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np


def points(path, total):
    """Retain acquisition order, quantizing to millimetres for the display only."""
    header, sep, raw = path.read_bytes().partition(b'end_header\n')
    if (not sep or not header.startswith(b'ply\nformat binary_little_endian 1.0\n')
            or not header.endswith(b'property uchar group\n')):
        raise ValueError('Expected a binary Survey PLY with group labels')
    pts = np.frombuffer(raw, dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3), ('label', 'u1')])
    stride = max(1, (total+369999)//370000)  # matches Survey.save
    if len(pts) != (total+stride-1)//stride or f'element vertex {len(pts)}\n'.encode() not in header:
        raise ValueError('PLY size does not match trace.npz')
    mm = np.rint(pts['xyz']*1000)
    if (not np.isfinite(mm).all() or (abs(mm) > 32767).any()
            or not np.isin(pts['label'], [0, 1, 5]).all()):
        raise ValueError('Point outside signed mm range, or unknown group')
    packed = np.empty(len(pts), dtype=[('xyz', '<i2', 3), ('label', 'u1')])
    packed['xyz'], packed['label'] = mm, pts['label']
    return b64encode(packed.tobytes()).decode('ascii'), stride


def traffic_log(rec, ticks, n):
    """Only publish observed XY cells. True carrier height anchors the 2D overlay."""
    if 'hard' not in rec or not bool(rec['hard']):
        return {}
    traffic, mover, wait = rec['traffic'], rec['mover'], rec['wait']
    contact = rec['cart_hit'] if 'cart_hit' in rec else np.zeros(n, bool)
    if (traffic.shape != (len(ticks), 108, 144) or mover.shape != (n, 3)
            or wait.shape != (n,) or contact.shape != (n,)):
        raise ValueError('Inconsistent traffic data')
    hits = []
    for k, grid in zip(ticks, traffic):
        cells = np.flatnonzero(grid).tolist()
        hits.append([round(float(mover[k, 2])*1000), *cells] if cells else [])
    return dict(traffic=hits, wait=wait.astype(int).tolist(), contact=contact.astype(int).tolist())


def build(root, out):
    root, out = Path(root), Path(out)
    with np.load(root/'trace.npz', allow_pickle=False) as rec:
        q, z = rec['q'], rec['ground']
        ticks, counts, coverage = rec['scan_ticks'], rec['npoints'], rec['coverage']
        dt = float(rec['dt'])
        supports = rec['support']
        riser = float(rec['riser']) if 'riser' in rec else None
        moving = traffic_log(rec, ticks, len(q))
    if (not len(q) or q.shape != (len(q), 19) or z.shape != (len(q),)
            or supports.shape != (len(q), 6, 4) or not np.isfinite(q).all()
            or not np.isfinite(z).all() or not np.isfinite(dt) or dt <= 0
            or not len(ticks) or ticks[0] != 0 or ticks[-1] >= len(q)
            or not (ticks.shape == counts.shape == coverage.shape)
            or (np.diff(ticks) <= 0).any() or counts[0] < 0 or (np.diff(counts) < 0).any()
            or not np.all((coverage >= 0) & (coverage <= 1))):
        raise ValueError('Inconsistent poses, scans or support records')
    cloud, stride = points(root/'cloud.ply', int(counts[-1]))
    w, x, y, u = q[:, 3:7].T
    heading = np.arctan2(2*(w*u+x*y), 1-2*(y*y+u*u))
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))]
    frames = np.rint(np.column_stack((q[:, :3], heading, z, distance))*1000).astype(int)
    # First top-face contact of each foot on each tread, indexed by simulation tick.
    first = np.where(supports.any(axis=0), supports.argmax(axis=0), -1)
    scans = np.column_stack((ticks, (counts+stride-1)//stride, np.rint(coverage*1e6))).astype(int)
    payload = dict(dt=dt, frames=frames.tolist(), scans=scans.tolist(),
                   first=first.tolist(), riser=riser, cloud=cloud, **moving)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    html = template.replace('__DATA__', json.dumps(payload, separators=(',', ':'), allow_nan=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print(f'{out} · {len(q)} poses · {len(scans)} scans · {scans[-1,1]:,} points · {out.stat().st_size:,} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing trace.npz and cloud.ply')
    parser.add_argument('--out', type=Path, required=True, help='Standalone .html output')
    build(**vars(parser.parse_args()))
