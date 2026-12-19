"""Offline MuJoCo stills and a true-speed 25 fps replay of the Go2 underpass.

Example:
    python -m exploration.confined_render --seed 301 --out runs/yaoqi/render \
        --trace runs/yaoqi/confined/301/adaptive/trace.npz --video

The poster views use the visual model with a teal Go2 shell, concrete grain
and a soft directional light rig. No camera or drawing data enter navigation.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from . import confined
from .movie import text
from .policy import PolicyWalker
from .rough_movie import smooth
from .surface import Surface

WIDTH, HEIGHT = 1920, 1080
FPS = 25
STATIC = np.array([1, 1, 0, 0, 1, 1], np.uint8)


def studio(model):
    """Material changes are confined to the offline render model."""
    vis = model.vis
    vis.headlight.ambient[:] = [.36, .40, .45]
    vis.headlight.diffuse[:] = [.25, .26, .27]
    vis.headlight.specular[:] = [.17, .17, .17]
    vis.rgba.fog[:] = [.78, .87, .94, 1.]
    vis.global_.fovy = 31.
    model.material('black').rgba[:3] = [.12, .14, .18]
    model.material('gray').rgba[:3] = [.12, .72, .75]
    # A low-contrast procedural grain, fixed in world space. Grade the paving
    # by slab centre height to keep the shallow steps legible in the wide shot.
    grain = np.random.default_rng(11).normal(245, 8, model.tex_data.size // 3)
    model.tex_data[:] = np.repeat(np.clip(grain, 0, 255).astype('u1'), 3)
    slab = model.material('slab')
    slab.rgba[:3] = [.54, .59, .61]
    exposed = model.geom_group == 5
    model.geom_matid[exposed] = slab.id
    z = model.geom_pos[exposed, 2]+model.geom_size[exposed, 2]
    model.geom_rgba[exposed, :3] *= (.88 + z[:, None]*3.1)


def camera(xyz, azimuth, elevation, distance, orthographic=False):
    cam = mj.MjvCamera()
    cam.lookat[:] = xyz
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.orthographic = orthographic
    return cam


def renderer(m, width, height, radius, film=False):
    # The shadow atlas must match the subject size, especially in close-up.
    v = m.vis
    v.global_.offwidth, v.global_.offheight = width, height
    v.quality.shadowsize = 2048 if film else 3072
    v.quality.offsamples = 2 if film else 4
    v.map.znear = .0007 if radius < 10 else .04
    v.map.shadowclip = radius/m.stat.extent
    v.map.fogstart, v.map.fogend = ((.06, .60) if radius < 10 else (3., 10.))
    return mj.Renderer(m, height, width, max_geom=m.ngeom+128)


def lights():
    """Stratified samples of a broad sun disc and diffuse skylight."""
    for k in range(10):
        a = k*2.39996323
        r = .21*math.sqrt(k/9)
        yield [1.17+r*math.cos(a), -.76+r*math.sin(a), -1.], [1.20, 1.09, .90], .54/10
    for k in range(24):
        a = k*2.39996323
        z = .86*k/24+.14
        r = math.sqrt(1-z*z)
        yield [r*math.cos(a), r*math.sin(a), -z], [.93, 1., 1.14], .46/24


def illuminate(r, cam, arm, direction, color):
    light = r.scene.lights[1]  # light 0 is the camera's fill light
    light.dir[:] = direction / np.linalg.norm(direction)
    light.pos[:] = cam.lookat-light.dir*arm
    light.diffuse[:] = color
    light.specular[:] = [.35, .35, .35]


def still(m, d, opt, cam, path, radius, span=None):
    """Use the same qpos and geometry for every incident light direction."""
    mj.mj_forward(m, d)
    with renderer(m, WIDTH, HEIGHT, radius) as r:
        r.update_scene(d, cam, scene_option=opt)
        if span:
            for eye in r.scene.camera:
                eye.frustum_bottom, eye.frustum_top = -span/2, span/2
        rgb = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        for direction, color, weight in lights():
            illuminate(r, cam, radius*1.15, direction, color)
            rgb += r.render().astype('f')*weight
    sky = (rgb == 0).all(axis=2)
    rgb = np.clip(rgb*1.11 - 8, 0, 255).astype('u1')
    rgb[sky] = [247, 249, 249] if span else [194, 216, 230]
    Image.fromarray(rgb).save(path)


def recording(path, seed):
    with np.load(path, allow_pickle=False) as f:
        rec = {k: f[k] for k in ('q50', 'q', 'time', 'clearance', 'coverage')}
    if len(rec['q50']) < 2 or not np.isfinite(rec['q50']).all():
        raise ValueError('Expected a finite, non-empty 50 Hz trace')
    ticks = np.rint(rec['time'] * 50).astype(int)
    np.testing.assert_allclose(rec['q50'][ticks], rec['q'], atol=1e-7, rtol=0.)
    summary = path.with_name('metrics.json')
    if summary.exists():
        meta = json.loads(summary.read_text())
        if meta['seed'] != seed or meta.get('scene') != 'confined':
            raise ValueError('Scene or seed does not match the trace')
        rec['mode'] = meta['mode']
    return rec


def interval(rec, at, seed):
    """Find an actual low-roof encounter, preferring entry and exit in view."""
    q = rec['q50']
    if at is not None:
        if not (0 <= at <= (len(q)-1)/50):
            raise ValueError('Requested centre outside recorded interval')
        centre = round(50*at)
    else:
        best, centre = -math.inf, len(q)//2
        x, y = q[:, 0], q[:, 1]
        for x0, y0, x1, y1, a, b, _ in confined.roofs(seed):
            inside = (x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)
            edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
            for left, right in edges.reshape(-1, 2):
                crossing = np.linalg.norm(q[right-1, :2]-q[left, :2])
                score = min(crossing, 2.) + 2*(max(a, b) <= .37)
                score += .3*(left > 130 and right+130 < len(q))
                if score > best:
                    best, centre = score, (left+right-1)//2
    first = max(0, min(centre-350, len(q)-700))
    return first, min(len(q), first+700), centre


def sight(m, d, pos, yaw, eye):
    """Fraction of the body visible from a candidate camera through the scene."""
    along = np.array([math.cos(yaw), math.sin(yaw), 0.])
    targets = pos+np.array([[.29], [0.], [-.19]])*along
    rays = np.vstack([targets, targets-[0., 0., .14]])-eye
    lengths = np.linalg.norm(rays, axis=1)
    ids, depth = np.empty(6, np.int32), np.empty(6)
    mj.mj_multiRay(m, d, eye, (rays/lengths[:, None]).ravel(), STATIC,
                   True, -1, ids, depth, None, 6, 4.)
    return np.mean((depth < 0.) | (depth >= lengths-.01))


def track(m, d, states):
    """Track the original trajectory from a stable side clear of pillars."""
    w, x, y, z = states[:, 3:7].T
    yaw = smooth(np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))), 12)
    focus = np.column_stack([smooth(v, 8) for v in states[:, :3].T])
    focus[:, 2] = .20 + np.maximum(smooth(focus[:, 2], 20)-.29, 0.)
    best = -math.inf
    samples = np.linspace(0, len(states)-1, min(24, len(states))).astype(int)
    for delta in (113, -113, 86, -86, 65, -65, 138, -138, 30, -30, 160, -160):
        angle = yaw + math.radians(delta)
        for distance in (1.68, 1.34):
            eyes = focus - distance*np.column_stack(
                [np.cos(angle), np.sin(angle), np.full_like(angle, .025)])
            seen = np.array([sight(m, d, states[i, :3], yaw[i], eyes[i]) for i in samples])
            score = seen.mean()+seen.min()-.001*abs(abs(delta)-113)+.07*distance
            if score > best:
                best, offset, arm = score, delta, distance
    return [camera(p, a+offset, 1.43, arm) for p, a in zip(focus, np.degrees(yaw))]


def annotate(image, rec, tick, start, stop):
    """Telemetry is computed at replay time, using the most recent 5 Hz scan."""
    t = tick/50
    j = np.searchsorted(rec['time'], t+1e-8, side='right')-1
    gap = rec['clearance'][j]
    value = f'{gap*100:.1f} cm' if np.isfinite(gap) else '开阔'
    im = Image.new('RGB', (1280, 816), '#102535')
    im.paste(image)
    draw = ImageDraw.Draw(im)
    labels = [
        ('Go2', '受限空间通行'),
        ('仿真时间', f'{t:.2f} s'),
        ('局部最小净空', value),
        ('机身原点 Z', f"{100*rec['q50'][tick, 2]:.1f} cm"),
        ('可达区覆盖率', f"{rec['coverage'][j]:.1%}"),
    ]
    for (title, value), x in zip(labels, (38, 294, 518, 767, 1025)):
        text(draw, x, 747, title, 18, '#a6c1cb')
        text(draw, x, 785, value, 27, '#87e9dc' if x in (38, 518) else 'white', bold=True)
    draw.rectangle((0, 720, 1280*(tick-start+2)/(stop-start), 723), '#5edccc')
    return im


def movie(m, d, opt, rec, start, stop, cams, path):
    temp = path.with_suffix('.tmp.mp4')
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', '1280x816', '-r', str(FPS), '-i', '-', '-an',
           '-c:v', 'libx264', '-threads', '3', '-pix_fmt', 'yuv420p', '-preset',
           'veryfast', '-crf', '16', '-movflags', '+faststart', str(temp)]
    with renderer(m, 1280, 720, 3., film=True) as r,             subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for tick, cam in zip(range(start, stop, 2), cams, strict=True):
            d.qpos[:] = rec['q50'][tick]
            mj.mj_forward(m, d)
            r.update_scene(d, cam, scene_option=opt)
            illuminate(r, cam, 3.5, [.63, -.55, -1.], [.86, .81, .71])
            rgb = r.render()
            rgb[(rgb == 0).all(axis=2)] = [194, 216, 230]
            image = Image.fromarray(rgb)
            frame = annotate(image, rec, tick, start, stop)
            proc.stdin.write(frame.tobytes())
    if proc.returncode:
        raise RuntimeError('ffmpeg failed')
    temp.replace(path)


def render(out, seed=301, trace=None, video=False, at=None):
    if trace is None and (video or at is not None):
        raise ValueError('Use --trace to replay a recording')
    out.mkdir(parents=True, exist_ok=True)
    m = confined.build(seed, visual=True)
    studio(m)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]
    info = {'seed': seed, 'width_m': confined.WIDTH, 'height_m': confined.HEIGHT}
    rec = recording(trace, seed) if trace else None
    if rec is None:
        PolicyWalker(m, d, Surface(m, d), *confined.START)
    else:
        d.qpos[:] = rec['q50'][0]
    still(m, d, opt, camera([20., 15., .62], 64., -34., 64., True),
          out/'scene.png', 27., span=30.5)
    still(m, d, opt, camera([5.5, 12.8, .49], 64., -23., 10.), out/'detail.png', 9.)
    if rec is None:
        cam = camera([*confined.START, .23], 64., -8., 1.68)
    else:
        start, stop, centre = interval(rec, at, seed)
        cams = track(m, d, rec['q50'][start:stop:2])
        index = (centre-start)//2
        tick = start+2*index
        cam = cams[index]
        d.qpos[:] = rec['q50'][tick]
        info.update(close_s=tick/50, mode=rec.get('mode'))
        if video:
            info.update(start_s=start/50, end_exclusive_s=stop/50, fps=FPS)
    still(m, d, opt, cam, out/'close.png', 3.)
    (out/'views.json').write_text(json.dumps(info, indent=2)+'\n')
    print(json.dumps(info), flush=True)
    if video:
        movie(m, d, opt, rec, start, stop, cams, out/'underpass.mp4')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=301)
    parser.add_argument('--out', type=Path, default=Path('runs/yaoqi/render'))
    parser.add_argument('--trace', type=Path, help='Recorded trace.npz')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--at', type=float, help='Centre time (s) for the excerpt')
    render(**vars(parser.parse_args()))
