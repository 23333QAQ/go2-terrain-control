"""Generate a synchronized 15 s film from two full scene 301 trial folders.

Each frame shows the corresponding 50 Hz simulation state. A terminated trial
is frozen and labelled with its stop time. We never extrapolate after a fall.
"""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from . import confined
from .confined_render import FPS, camera, illuminate, recording, renderer, studio
from .movie import dot, text
from .rough_movie import smooth

SEED = 301
DURATION = 15
W, H = 1920, 1080
TW, TH = 900, 500
INK, MUTED, GRID = '#112b38', '#516d79', '#d4e0e2'
RUNS = [('terrain', '地形风险规划', '#b25438'), ('adaptive', '净空感知与自适应姿态', '#00796c')]


def load(root, mode):
    folder = root/str(SEED)/mode
    rec = recording(folder/'trace.npz', SEED)
    meta = json.loads((folder/'metrics.json').read_text())
    with np.load(folder/'trace.npz', allow_pickle=False) as src:
        counts = src['roof_contact']
    if (rec['mode'] != mode or counts.shape != rec['time'].shape or
            counts[-1] != meta['roof_ticks'] or (counts[1:] < counts[:-1]).any() or
            len(rec['q50']) != round(meta['elapsed_s']*50)+1):
        raise ValueError(f'Inconsistent trajectory in {folder}')
    q = rec['q50'][:DURATION*50]
    w, x, y, z = q[:, 3:7].T
    tilt = np.degrees(np.arccos(np.clip(1-2*(x*x+y*y), -1., 1.)))
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    # The same low, fixed side-on camera in both views, tracking a turn only
    # beyond the middle of the slab to keep the dog visible on departure.
    azimuth = 74 + np.degrees(smooth(yaw, 18))*np.clip((q[:, 0]-5.5)/1.4, 0., 1.)
    cams = [camera((x+.05, y, .235), a, 1.43, 1.56)
            for x, y, a in zip(smooth(q[:, 0], 12), smooth(q[:, 1], 12), azimuth)]
    rec.update(meta=meta, counts=counts, tilt=tilt, cams=cams)
    return rec


def location(left, x, z):
    """Both sections share identical horizontal (m) and vertical (cm) axes."""
    return round(left+46+(x-1.6)*131), round(962-(z-.15)*665)


def layout():
    image = Image.new('RGB', (W, H), '#f5f8f8')
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 102), INK)
    text(draw, 44, 49, 'Go2', 43, '#89edd5', bold=True)
    text(draw, 173, 49, '低净空通行对照', 38, 'white', bold=True)
    text(draw, 592, 51, '场景 301    /    MuJoCo    /    原速同步回放', 25, '#c2d5dd')
    a, _, b, _, height, end, _ = next(confined.roofs(SEED))
    if height != end:
        raise ValueError('The entrance profile requires a level slab')
    for i, (_, name, color) in enumerate(RUNS):
        left = 44 + 932*i
        draw.rectangle((left, 126, left+8, 160), color)
        text(draw, left+24, 143, name, 30, INK, bold=True)
        for j, label in enumerate(('机身原点 Z', '机身倾角', '累计触顶周期')):
            text(draw, left+308*j, 714, label, 20, MUTED)
        text(draw, left, 799, '机身原点轨迹', 21, INK, bold=True)
        text(draw, left+TW, 799, 'Z (cm)', 19, MUTED, 'rm')
        for z in (.15, .20, .25, .30, .35):
            _, y = location(left, 0., z)
            draw.line((left+46, y, left+TW, y), GRID, 2)
            text(draw, left+31, y, f'{z*100:.0f}', 16, MUTED, 'rm')
        for x in range(2, 8):
            u, y = location(left, x, .15)
            draw.line((u, y, u, y+5), MUTED, 2)
            text(draw, u, y+23, str(x), 18, MUTED, 'mm')
        text(draw, left+TW, 985, 'X (m)', 18, MUTED, 'rm')
        u, _ = location(left, a, .35)
        v, y = location(left, b, height)
        draw.rectangle((u, 805, v, y), '#ffcb83')
        draw.line((u, y, v, y), '#b56113', 3)
        text(draw, (u+v)//2, (y+805)//2, f'入口净空 {100*height:.1f} cm',
             19, '#6e3c0b', 'mm', True)
    text(draw, 44, 1043, '橙色标出顶板下缘。曲线按世界坐标绘制，横纵轴比例不同。', 21, MUTED)
    text(draw, 1876, 1043, '触顶按 50 Hz 控制周期累计，每周期最多计一次。', 21, MUTED, 'rm')
    return image


def panel(image, left, rec, tile, step, color):
    draw = ImageDraw.Draw(image)
    image.paste(tile, (left, 184))
    q = rec['q50'][:step+1]
    j = np.searchsorted(rec['time'], step/50+1e-8, side='right')-1
    n = rec['counts'][j]
    if step == len(rec['q50'])-1:
        result = '跌倒' if rec['meta']['status'] == 'fall' else '终止'
        text(draw, left+TW, 143, f'{step/50:.2f} s {result}，画面定格', 24, '#a93628', 'rm', True)
    values = (f'{100*q[-1, 2]:.1f} cm', f"{rec['tilt'][step]:.1f}°", str(n))
    for j, value in enumerate(values):
        text(draw, left+308*j, 751, value, 33,
             '#a93628' if j == 2 and n else INK, bold=True)
    path = [location(left, state[0], state[2]) for state in q]
    draw.line(path, color, width=4, joint='curve')
    dot(draw, *path[-1], 9, color, 'white', 2)


def render(root, out):
    trials = [load(root, key) for key, _, _ in RUNS]
    np.testing.assert_allclose(trials[0]['q50'][0], trials[1]['q50'][0], atol=1e-7)
    out.mkdir(parents=True, exist_ok=True)
    m = confined.build(SEED, visual=True)
    studio(m)
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]
    bg = layout()
    target = out/'gate-comparison.mp4'
    temp = target.with_suffix('.tmp.mp4')
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an',
           '-c:v', 'libx264', '-threads', '3', '-pix_fmt', 'yuv420p', '-preset',
           'veryfast', '-crf', '16', '-movflags', '+faststart', str(temp)]
    tiles = [None, None]
    with renderer(m, TW, TH, 3., film=True) as r, \
            subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for tick in range(0, DURATION*50, 2):
            image = bg.copy()
            draw = ImageDraw.Draw(image)
            text(draw, W-44, 50, f'{tick/50:.2f} s', 36, 'white', 'rm', True)
            draw.rectangle((0, 99, W*(tick+2)/(DURATION*50), 103), '#55d7bc')
            for i, rec in enumerate(trials):
                k = min(tick, len(rec['q50'])-1)
                if tick-k < 2:
                    cam = rec['cams'][k]
                    d.qpos[:] = rec['q50'][k]
                    mj.mj_forward(m, d)
                    r.update_scene(d, cam, scene_option=opt)
                    illuminate(r, cam, 3.5, [.63, -.55, -1.], [.86, .81, .71])
                    rgb = r.render()
                    rgb[(rgb == 0).all(axis=2)] = [194, 216, 230]
                    tiles[i] = Image.fromarray(rgb)
                panel(image, 44+932*i, rec, tiles[i], k, RUNS[i][2])
            if tick == 472:
                image.save(target.with_suffix('.png'))
            proc.stdin.write(image.tobytes())
    if proc.returncode:
        raise RuntimeError('ffmpeg failed')
    temp.replace(target)
    print(target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Parent of 301/')
    parser.add_argument('--out', type=Path, default=Path('runs/yaoqi/render'))
    render(**vars(parser.parse_args()))
