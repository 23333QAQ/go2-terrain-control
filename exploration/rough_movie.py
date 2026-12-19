"""Close-up MuJoCo replay of automatically selected rough terrain excerpts.

Render the recorded 50 Hz states at 25 fps without altering any poses. The
planner's map is replayed independently, one actual laser update at a time.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import world
from .movie import dog, diamond
from .surface import Surface
from .walk import NAMES

FPS = 25
W, H = 1600, 900
VIEW = (1024, 576)
BOX = (480, 360)
INK, SUB, TEAL = '#10283d', '#4c6978', '#007b63'
MINT, GOLD = '#70ebc7', '#f3a13d'
MODES = {'seam': 'PPO / Fine terrain risk', 'utility': 'PPO / Utility',
         'frozen_risk': 'Frozen PPO / Terrain risk', 'ik': 'IK / Gain', 'nearest': 'PPO / Nearest frontier',
         'gain': 'PPO / Joint scoring', 'risk': 'PPO / Terrain risk',
         'ik_risk': 'IK / Terrain risk', 'frozen': 'Frozen PPO / Joint scoring'}
CATEGORIES = {'brick': 'Broken masonry', 'slab': 'Offset slabs', 'beam': 'Fallen beams',
              'ramp': 'Low ramps', 'turn': 'Changing direction', 'walk': 'Traversal'}
RESULT = {'budget': 'Time limit', 'returned': 'Returned', 'fall': 'Fall',
          'route_timeout': 'Route timeout', 'no_safe_start': 'Blocked start',
          'no_safe_return': 'Blocked return'}


@lru_cache(maxsize=None)
def font(size, bold):
    suffix = ' Bold' if bold else ''
    latin = 'DejaVuSans-Bold' if bold else 'DejaVuSans'
    files = (f'/usr/share/fonts/truetype/dejavu/{latin}.ttf',
             f'/System/Library/Fonts/Supplemental/Arial{suffix}.ttf',
             '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
    return ImageFont.truetype(next(f for f in files if Path(f).is_file()), size)


def label(d, x, y, value, size, fill=INK, bold=False, right=False):
    d.text((x, y), value, font=font(size, bold), fill=fill, anchor='rm' if right else 'lm')


def load(root, seed, mode, scale):
    folder = root / str(seed) / mode
    metrics = json.loads((folder / 'metrics.json').read_text())
    if metrics['mode'] != mode or metrics['seed'] != seed:
        raise ValueError('Trace does not match the requested run')
    if scale is not None and not math.isclose(metrics['scale'], scale):
        raise ValueError('Requested terrain scale differs from the trial')
    with np.load(folder / 'trace.npz', allow_pickle=False) as npz:
        r = dict(npz)
    ticks = np.rint(r['time'] * 50).astype(int)
    if 'q50' not in r:
        raise ValueError('Run exploration.rough_run to record q50 before rendering')
    if len(r['q50']) != ticks[-1] + 1 or not np.isfinite(r['q50']).all():
        raise ValueError('Invalid 50 Hz trajectory')
    np.testing.assert_allclose(r['q50'][ticks], r['q'], rtol=0., atol=1e-7)
    return metrics, r


def contacts(model, data, feet):
    """Classify contacts at this exact rendered pose, including swing."""
    state = ['air'] * 4
    for a, b in data.contact.geom:
        if min(a, b) < 0:
            continue
        foot, terrain = (a, b) if a in feet else (b, a)
        if foot not in feet:
            continue
        j = feet.index(foot)
        if model.geom_group[terrain] == 5:
            state[j] = model.geom(terrain).name.split('_')[0]
        elif model.geom_group[terrain] == 1 and state[j] == 'air':
            state[j] = 'floor'
    return state


def excerpts(model, data, r):
    """Choose up to three separate 8 s intervals by contact type and yaw."""
    feet = [model.geom(s).id for s in NAMES]
    hits = np.zeros((len(r['time']), 4))
    for i, q in enumerate(r['q']):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        touching = contacts(model, data, feet)
        hits[i] = [touching.count(kind) for kind in ('brick', 'slab', 'beam', 'ramp')]
    length = min(40, len(hits)-1)
    if length < 2:
        raise ValueError('Not enough movement samples to render')
    window = np.hanning(length+1)
    window /= window.sum()
    d = r['distance'][length:] - r['distance'][:-length]
    yaw = np.unwrap(r['pose'][:, 2])
    angle = np.abs(yaw[length:] - yaw[:-length])
    score = np.column_stack([np.convolve(v, window, 'valid') for v in hits.T])
    motion = np.minimum(1., d / 2.5)
    quality = {
        'turn': np.minimum(angle, 2.2) * (.4 + score.sum(1)) * motion * (angle > .8),
        'walk': d,
    }
    for i, kind in enumerate(('brick', 'slab', 'beam', 'ramp')):
        quality[kind] = score[:, i] * motion

    # Do not label an excerpt as a crossing without measured foot contact.
    valid = np.ones(len(d), bool)
    clips = []
    for category in ('brick', 'slab', 'turn', 'beam', 'ramp', 'walk', 'walk', 'walk'):
        if not valid.any() or len(clips) == 3:
            break
        scores = np.where(valid, quality[category], -1.)
        start = int(scores.argmax())
        if scores[start] < .05 and not (category == 'walk' and not clips):
            continue
        stop = start + length
        clips.append((start, stop, category))
        valid[max(0, start-length+1):stop] = False
    return sorted(clips)


def smooth(values, r):
    return np.convolve(np.pad(values, r, mode='edge'), np.ones(2*r+1)/(2*r+1), mode='valid')


def cameras(poses, boxes, kind):
    """Choose a tracking side and raise the camera before a wall blocks it."""
    q = poses[:, 3:7].T
    yaw = smooth(np.unwrap(np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),
                                     1-2*(q[2]**2+q[3]**2))), 10)
    x = smooth(poses[:, 0], 4) + .06*np.cos(yaw)
    y = smooth(poses[:, 1], 4) + .06*np.sin(yaw)
    z = smooth(poses[:, 2], 6) - .095
    lookat = np.column_stack((x, y, z))
    distance, ideal, base = {
        'turn': (1.72, 55, 31),
        'slab': (1.47, 111, 19),
    }.get(kind, (1.46, 76, 23))
    x0, y0, x1, y1 = np.asarray(boxes).T
    best = None
    for offset in (76, -76, 111, -111, 55, -55, 130, -130, 30, -30):
        azimuth = yaw + math.radians(offset)
        vx, vy = -np.cos(azimuth[:, None]), -np.sin(azimuth[:, None])
        vx = np.where(np.abs(vx)<1e-8, 1e-8, vx)
        vy = np.where(np.abs(vy)<1e-8, 1e-8, vy)
        left, right = (x0-.15-x[:, None])/vx, (x1+.15-x[:, None])/vx
        bottom, top = (y0-.15-y[:, None])/vy, (y1+.15-y[:, None])/vy
        near = np.maximum(np.minimum(left, right), np.minimum(bottom, top))
        far = np.minimum(np.maximum(left, right), np.maximum(bottom, top))
        clearance = np.where(far>=np.maximum(near, 0.), near, np.inf).min(axis=1)
        pitch = np.maximum(base, np.degrees(np.arccos(np.clip(clearance/distance, .12, 1.))))
        pitch = smooth(np.lib.stride_tricks.sliding_window_view(
            np.pad(pitch, 8, mode='edge'), 17).max(axis=1), 8)
        cost = pitch.mean()+.3*pitch.max()+.27*abs(abs(offset)-ideal)
        if best is None or cost < best[0]:
            best = (cost, np.degrees(azimuth), pitch)
    return zip(lookat, best[1], -best[2], [distance]*len(poses))


class LiveMap:
    def __init__(self, record, top):
        self.r, self.step = record, -1
        self.grid = np.zeros_like(record['grid'])
        self.top = top
        z = np.nan_to_num(record['elevation'], nan=0.)
        self.index = 2 + np.rint(np.clip(z / max(top, .001), 0., 1.)*100).astype('u1')
        self.layer = Image.new('P', self.grid.shape[::-1])
        ramp = np.linspace([226, 240, 238], [229, 131, 58], 101)
        self.layer.putpalette(np.vstack(([34, 60, 78], [6, 23, 34], ramp)).astype('u1').tobytes())
        self.im = None

    def get(self, step):
        if step == self.step:
            return self.im
        r = self.r
        for i in range(self.step+1, step+1):
            part = slice(r['offsets'][i], r['offsets'][i+1])
            self.grid.ravel()[r['cells'][part]] = r['values'][part]
        self.step = step
        values = np.where(self.grid == 1, self.index, self.grid == 2)
        self.layer.frombytes(values[::-1].tobytes())
        tile = self.layer.resize(BOX, Image.Resampling.NEAREST).convert('RGB')
        d = ImageDraw.Draw(tile, 'RGBA')
        scale = BOX[0] / world.WIDTH

        def xy(p):
            return p[0]*scale, BOX[1]-p[1]*scale

        x, y = xy(r['pose'][step])
        yaw = r['pose'][step, 2]
        beams = r['ranges'][step, ::10]
        for j, length in enumerate(beams):
            a = yaw + j*2*math.pi/len(beams)
            d.line((x, y, x+length*scale*math.cos(a), y-length*scale*math.sin(a)),
                   (8, 131, 113, 112))
        d.line([xy(p) for p in r['pose'][:step+1]], TEAL, 3)
        diamond(d, *xy(r['goal'][step]), 8)
        dog(d, x, y, yaw)
        self.im = tile
        return tile


def backdrop(s, top):
    im = Image.new('RGB', (W, H), '#f3f7f7')
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 92), INK)
    label(d, 32, 45, 'Go2', 40, MINT, True)
    label(d, 146, 45, 'Rubble traversal', 35, 'white', True)
    label(d, 1568, 45, f"{MODES[s['mode']]}    /    Floor {s['seed']}    /    MuJoCo",
          24, '#d1e4e9', right=True)
    label(d, 1088, 132, 'Observed terrain', 24, INK, True)
    label(d, 1568, 132, '40 x 30 m', 20, SUB, right=True)
    label(d, 1088, 551, 'Elevation', 19, SUB)
    for x, c in enumerate(np.linspace([226, 240, 238], [229, 131, 58], 180).astype(int)):
        d.line((1254+x, 544, 1254+x, 558), tuple(c))
    label(d, 1240, 551, '0', 18, SUB, right=True)
    label(d, 1446, 551, f'{100*top:.1f} cm', 18, SUB)
    for i, (name, color) in enumerate([('Unknown', '#223c4e'), ('Obstacle', '#061722'),
                                       ('Path', TEAL)]):
        x = 1088 + 130*i
        d.rectangle((x, 583, x+14, 597), color)
        label(d, x+24, 590, name, 18, SUB)
    diamond(d, 1468, 590, 8)
    label(d, 1487, 590, 'Goal', 18, SUB)
    d.rounded_rectangle((1088, 623, 1568, 742), 10, INK)
    label(d, 1108, 652, 'REACHABLE AREA', 16, '#bfdae2', True)
    label(d, 1108, 710, 'Coverage', 22, 'white')
    for x, name in [(32, 'TRAVEL'), (268, 'BODY TILT'), (511, 'MECH. WORK')]:
        label(d, x, 787, name, 17, SUB, True)
    label(d, 752, 787, 'FOOT CONTACT', 17, SUB, True)
    for j, (color, name) in enumerate([('#b6c6d1', 'Air'), (TEAL, 'Floor'), (GOLD, 'Rubble')]):
        x = 1100 + 141*j
        d.ellipse((x, 779, x+14, 793), color)
        label(d, x+21, 786, name, 18, SUB)
    status = RESULT.get(s['status'], 'Stopped')
    label(d, 1568, 830, f'1x excerpts   /   Run end {s["elapsed_s"]:.1f} s   /   {status}',
          17, SUB, right=True)
    return im


def compose(bg, row, camera, tile, feet, tilt, t, i, rec, s):
    im = bg.copy()
    d = ImageDraw.Draw(im)
    label(d, 32, 132, row, 25, INK, True)
    label(d, 1056, 132, f'Simulation    {t:.2f} s', 22, SUB, right=True)
    im.paste(camera, (32, 166))
    im.paste(tile, (1088, 166))
    fraction = rec['coverage'][i]
    label(d, 1547, 676, ' >99.9%' if .9995 <= fraction < 1 else f'{fraction:.1%}', 31, MINT, True, right=True)
    d.rounded_rectangle((1254, 706, 1547, 714), 4, '#365469')
    d.rectangle((1254, 706, 1254+293*fraction, 714), MINT)
    label(d, 32, 828, f"{rec['distance'][i]:.1f} m", 30, TEAL, True)
    label(d, 268, 828, f'{tilt:.1f}°', 30, TEAL, True)
    label(d, 511, 828, f"{rec['work'][i]/1000:.2f} kJ", 30, TEAL, True)
    for j, kind in enumerate(feet):
        x = 752 + 76*j
        color = {'air': '#b6c6d1', 'floor': TEAL}.get(kind, GOLD)
        d.rounded_rectangle((x, 810, x+66, 846), 6, color)
        label(d, x+19, 828, NAMES[j], 18, 'white' if kind == 'floor' else INK, True)
    d.rectangle((32, 871, 1568, 877), '#d5e4e6')
    d.rectangle((32, 871, 32+1536*t/s['elapsed_s'], 877), TEAL)
    return im


def render(root, seed, mode, scale=None, preview=False):
    s, r = load(root, seed, mode, scale)
    m = world.build(seed, visual=True, rough=s['scale'])
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    surface = Surface(m, d)
    np.testing.assert_allclose(surface.observed(r['grid']), r['elevation'],
                               equal_nan=True, atol=1e-5, rtol=0)
    clips = excerpts(m, d, r)
    top = float(np.max(surface.centres))
    bg = backdrop(s, top)
    mapping = LiveMap(r, top)
    ids = [m.geom(name).id for name in NAMES]
    option = mj.MjvOption()
    option.geomgroup[4:] = 1  # visual fragments and physical rough surfaces
    m.vis.global_.fovy = 34.
    m.vis.map.shadowclip = .048
    m.vis.quality.shadowsize = 1536
    cam = mj.MjvCamera()
    prefix = f'rough-{mode}' + ('-preview' if preview else '')
    target = root / (prefix+'.mp4')
    temporary = target.with_suffix('.tmp.mp4')
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
            'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-vcodec',
            'libx264', '-threads', '3', '-pix_fmt', 'yuv420p', '-preset', 'veryfast',
            '-crf', '17', '-movflags', '+faststart', str(temporary)]
    info = dict(seed=seed, mode=mode, scale=s['scale'], trial_status=s['status'],
                end_s=s['elapsed_s'], fps=FPS, preview=preview, clips=[])
    cover = next((k for k, clip in enumerate(clips) if clip[2] == 'brick'), 0)
    frames = 0
    with mj.Renderer(m, VIEW[1], VIEW[0], max_geom=m.ngeom+100) as renderer, \
            subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for k, (start, stop, kind) in enumerate(clips):
            a, b = np.rint(r['time'][[start, stop]] * 50).astype(int).tolist()
            if preview:
                a = max(a, (a+b)//2-25)
                b = min(b, a+50)
            states = r['q50'][a:b:2]
            entry = dict(kind=kind, start_s=a/50, end_s=b/50, frames=len(states))
            print(entry, flush=True)
            info['clips'].append(entry)
            title = f"{k+1:02d} / {len(clips):02d}     {CATEGORIES[kind]}"
            cams = cameras(states, world.obstacles(seed), kind)
            for f, (q, view) in enumerate(zip(states, cams, strict=True)):
                t = (a + 2*f)/50
                i = np.searchsorted(r['time'], t+1e-8, side='right') - 1
                cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = view
                # The light follows the subject to concentrate the shadow map.
                m.light_pos[0] = q[:3] + [-1.48, -2.2, 4.]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                renderer.update_scene(d, cam, scene_option=option)
                camera = Image.fromarray(renderer.render())
                tilt = math.degrees(math.acos(np.clip(d.xmat[1, 8], -1., 1.)))
                frame = compose(bg, title, camera, mapping.get(i), contacts(m, d, ids),
                                tilt, t, i, r, s)
                if f == len(states)//2:
                    frame.save(root / f'{prefix}-{k+1}.png')
                    if k == cover:
                        frame.save(target.with_suffix('.png'))
                proc.stdin.write(frame.tobytes())
                frames += 1
    if proc.returncode:
        raise RuntimeError(f'ffmpeg failed with status {proc.returncode}')
    temporary.replace(target)
    info['duration_s'] = frames/FPS
    target.with_suffix('.json').write_text(json.dumps(info, indent=2)+'\n')
    print(target, frames, 'frames', info['duration_s'], 's')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/rough'))
    parser.add_argument('--seed', type=int, default=201)
    parser.add_argument('--mode', choices=MODES, default='gain')
    parser.add_argument('--scale', type=float, help='Verify the scale recorded by rough_run')
    parser.add_argument('--preview', action='store_true', help='Render only 1 s per clip')
    args = parser.parse_args()
    render(args.out, args.seed, args.mode, args.scale, args.preview)
