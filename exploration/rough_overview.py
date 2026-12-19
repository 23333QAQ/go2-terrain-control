"""Offline atlas of the uneven floor, registered to one saved Go2 trajectory."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from . import world
from .movie import INK, MUTE, RESULT, dot, percent, text
from .rough_movie import cameras, contacts
from .walk import NAMES

MINT, SEA, ORANGE, PAPER = '#7deacc', '#00745e', '#a64211', '#f3f6f5'
MODES = {'seam': 'PPO · 板缝风险规划', 'utility': 'PPO · 效用前沿',
         'frozen_risk': '冻结 PPO · 地形风险规划', 'risk': 'PPO · 地形风险规划', 'gain': 'PPO · 信息增益',
         'nearest': 'PPO · 最近前沿', 'ik': 'IK · 信息增益',
         'ik_risk': 'IK · 地形风险规划', 'frozen': '冻结 PPO · 信息增益'}
KIND = {'brick': '错台碎砖', 'slab': '倾斜断板', 'beam': '低矮横梁',
        'ramp': '缓坡', 'floor': '平地'}
MAP_X, MAP_Y, MAP_W, MAP_H = 40, 126, 1176, 882


def scenes(model, data, q, seed):
    """Choose actual contact frames, favouring separate locations and low views."""
    feet = [model.geom(name).id for name in NAMES]
    candidates = {kind: [] for kind in KIND}
    # At most about 2,500 samples regardless of mission duration.
    for i in range(0, len(q), max(1, len(q) // 2500)):
        data.qpos[:] = q[i]
        mj.mj_forward(model, data)
        hits = contacts(model, data, feet)
        for kind in set(hits) - {'air'}:
            candidates[kind].append((i, hits.count(kind)))
    selected = []
    boxes = world.obstacles(seed)
    for kind, options in candidates.items():
        if not options:
            continue
        best = None
        for i, count in options[::max(1, len(options)//35)]:
            delta = min([np.linalg.norm(q[i, :2] - q[j, :2]) for j, _, _ in selected] +
                        [np.linalg.norm(q[i, :2] - q[0, :2]),
                         np.linalg.norm(q[i, :2] - q[-1, :2])])
            cam = next(cameras(q[i:i+1], boxes, kind))
            score = min(6., delta) + count + .14*cam[2] - 4*(delta < 2.2)
            if best is None or score > best[0]:
                best = score, (i, kind, cam)
        selected.append(best[1])
        if len(selected) == 2:
            break
    # Short runs can stop before encountering a second kind of surface.
    if len(selected) < 2:
        for i in [len(q)-1, 0][:2-len(selected)]:
            selected.append((i, 'walk', next(cameras(q[i:i+1], boxes, 'walk'))))
    return sorted(selected, key=lambda item: item[0])


def overhead(model, data, opt):
    """An orthographic camera with a known metric projection, north up."""
    cam = mj.MjvCamera()
    cam.orthographic = 1
    cam.azimuth, cam.elevation, cam.distance = 90., -90., 50.
    cam.lookat[:] = [world.WIDTH/2, world.HEIGHT/2, 0.]
    h, w = 1200, 1600
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    with mj.Renderer(model, h, w, max_geom=model.ngeom+128) as renderer:
        renderer.update_scene(data, cam, scene_option=opt)
        for eye in renderer.scene.camera:
            eye.frustum_bottom, eye.frustum_top = -world.HEIGHT/2, world.HEIGHT/2
        return Image.fromarray(renderer.render()).resize((MAP_W, MAP_H), Image.Resampling.LANCZOS)


def pin(d, x, y, name, color):
    dot(d, x, y, 20, color, 'white', 3)
    text(d, x, y, name, 22, 'white', 'mm', True)


def route(im, xy, phase, chosen):
    # Supersample the two-colour trail to preserve corners of the actual path.
    pts = np.column_stack((xy[:, 0], world.HEIGHT-xy[:, 1]))*MAP_W/world.WIDTH
    layer = Image.new('RGBA', (MAP_W*2, MAP_H*2))
    d = ImageDraw.Draw(layer)
    paths = np.split(np.arange(len(phase)), np.where(np.diff(phase > 0))[0] + 1)
    for width in [12, 7]:
        for ids in paths:
            seg = pts[max(0, ids[0]-1):ids[-1]+1]
            color = ORANGE if phase[ids[0]] else SEA
            d.line([tuple(v) for v in 2*seg], 'white' if width == 12 else color, width)
    layer = layer.resize((MAP_W, MAP_H), Image.Resampling.LANCZOS)
    im.paste(layer, (MAP_X, MAP_Y), layer)
    d = ImageDraw.Draw(im)
    pts += [MAP_X, MAP_Y]
    dot(d, *pts[0], 14, 'white', INK, 4)
    dot(d, *pts[-1], 8, ORANGE, 'white', 2)
    for (idx, _, _), marker in zip(chosen, 'AB'):
        x, y = pts[idx]
        side = 1 if x < MAP_X + MAP_W - 65 else -1
        sy = -1 if y > MAP_Y + 65 else 1
        bx, by = x+side*34, y+sy*34
        d.line((x, y, bx, by), INK, 4)
        dot(d, x, y, 6, INK, 'white', 2)
        pin(d, bx, by, marker, INK)


def render(root, seed, mode):
    folder = root / str(seed) / mode
    s = json.loads((folder / 'metrics.json').read_text())
    if (s['seed'], s['mode']) != (seed, mode):
        raise ValueError('Run metadata disagrees with requested seed or mode')
    with np.load(folder / 'trace.npz', allow_pickle=False) as r:
        q, t, phase, tilt = [r[k] for k in ('q', 'time', 'phase', 'tilt')]
    model = world.build(seed, visual=True, rough=s['scale'])
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[4:6] = 1
    selected = scenes(model, data, q, seed)
    data.qpos[:] = q[0]
    mj.mj_forward(model, data)
    ids = np.where(model.geom_group == 5)[0]
    zmax = data.geom_xpos[ids, 2] + (abs(data.geom_xmat[ids, 6:9])*model.geom_size[ids]).sum(axis=1)
    peak = zmax.max(initial=0.)*100

    im = Image.new('RGB', (1920, 1080), PAPER)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1920, 100), INK)
    text(d, 40, 48, 'Go2', 46, MINT, bold=True)
    text(d, 167, 48, '震后楼层探索与落足', 40, 'white', bold=True)
    text(d, 640, 50, f'场景 {seed}    /    {MODES[mode]}    /    {RESULT.get(s["status"], "终止")}',
         24, '#c4dbe5', limit=680)
    text(d, 1880, 49, '40 × 30 m     /     13 个房间     /     MuJoCo', 24, 'white', 'rm')
    im.paste(overhead(model, data, opt), (MAP_X, MAP_Y))
    route(im, q[:, :2], phase, selected)

    right = 1256
    text(d, right, 148, '仿真轨迹', 25, INK, bold=True)
    text(d, 1880, 148, f'{s["travel_m"]:.1f} m    ·    {s["elapsed_s"]:.1f} s    ·    可达覆盖 {percent(s["reachable_coverage"])}',
         23, SEA, 'rm', True, limit=500)
    text(d, right, 193, f'地面构件 {len(ids):,} 块    /    最高 {peak:.1f} cm    /    特写取自仿真回放',
         21, MUTE, limit=624)
    with mj.Renderer(model, 468, 936, max_geom=model.ngeom+128) as renderer:
        for row, (idx, kind, view) in enumerate(selected):
            y = 230 + row*404
            data.qpos[:] = q[idx]
            mj.mj_forward(model, data)
            cam = mj.MjvCamera()
            cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = view
            renderer.update_scene(data, cam, scene_option=opt)
            shot = Image.fromarray(renderer.render()).resize((624, 312), Image.Resampling.LANCZOS)
            im.paste(shot, (right, y))
            pin(d, right+36, y+36, 'AB'[row], INK)
            text(d, right, y+347, KIND.get(kind, '运动回放'), 27, INK, bold=True)
            text(d, 1880, y+347, f'仿真 {t[idx]:.1f} s    /    机身倾角 {tilt[idx]:.1f}°',
                 22, MUTE, 'rm')
    y = 1043
    for x, label, color in [(40, '探索', SEA), (186, '返航', ORANGE)]:
        d.line((x, y, x+44, y), color, 5)
        text(d, x+56, y, label, 21, MUTE)
    dot(d, 332, y, 10, 'white', INK, 3)
    text(d, 354, y, '起点', 21, MUTE)
    dot(d, 461, y, 8, ORANGE)
    text(d, 483, y, '末帧', 21, MUTE)
    text(d, 616, y, '北向上', 21, MUTE)
    d.line((746, y-5, 746, y+5, 893, y+5, 893, y-5), INK, 3)
    text(d, 907, y, '5 m', 20, MUTE)
    text(d, 1880, y, '全局场景仅用于离线展示。规划使用机器人沿途观测到的地图。', 21, MUTE, 'rm')
    im.save(root/'scene.png')
    print(f'{root}/scene.png', [(k, float(t[i])) for i, k, _ in selected])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/rough'))
    parser.add_argument('--seed', type=int, default=221)
    parser.add_argument('--mode', choices=MODES, default='risk')
    args = parser.parse_args()
    render(args.out, args.seed, args.mode)
