"""Replay a recorded Go2 ascent, synchronized with the measured elevation map.

    python -B -m exploration.terrace.movie --trace runs/yaoqi/terrace/main/trace.npz \
        --out runs/yaoqi/terrace/movie

Requires ffmpeg with libx264 and a Chinese font supported by exploration.movie.
The visual model is used only for forward kinematics. The camera is smoothed,
never qpos. The right panel reads only recorded maps at or before the frame.
"""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..confined_render import camera, illuminate, still, studio
from ..movie import dot, text
from ..rough_movie import smooth
from .scene import build, EDGE, HEIGHT, LANDING, RES, RISER, SHAPE, STEPS, TREAD, WIDTH


W, H, FPS, HZ = 1920, 1080, 25, 50
VIEW = (1068, 644)
MAP = (720, 540)
X0, X1, Y = 48, 1152, 164
NAVY, WHITE, SUB, RULE = '#0a1824', '#f4f8fb', '#a9c1cf', '#294253'
MINT, GOLD = '#68e4c9', '#ffd450'
HEIGHTS = np.array([[43, 124, 181], [53, 181, 182], [140, 227, 176]], dtype=float)
WALL, ROOF, UNSEEN = (234, 241, 246), (255, 132, 81), (20, 40, 57)


TRAFFIC = (252, 44, 70)


class Trace:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            for name in ('q', 'ground', 'scan_ticks', 'height', 'wall', 'roof', 'coverage'):
                setattr(self, name, data[name])
            self.riser = float(data.get('riser', RISER))
            self.seed = int(data.get('seed', 41))
            self.goals = np.asarray(data.get('goals', [])).reshape(-1, 4)
            self.support = data.get('support')
            self.hard = bool(data.get('hard', False))
            if self.hard:
                self.mover = data['mover']
                self.wait = data['wait'].astype(bool, copy=False)
                self.traffic = data['traffic'].astype(bool, copy=False)
            if not np.isclose(float(data.get('dt', 1/HZ)), 1/HZ):
                raise ValueError('Expected 50 Hz pose records')
        n, k = len(self.q), len(self.scan_ticks)
        if (self.q.shape != (n, 19) or n < 2 or self.ground.shape != (n,) or
                not np.isfinite(self.q).all() or not np.isfinite(self.ground).all()):
            raise ValueError('Expected finite 50 Hz Go2 poses and ground elevations')
        if (self.scan_ticks.shape != (k,) or k == 0 or self.scan_ticks[0] < 0 or
                self.scan_ticks[-1] >= n or (np.diff(self.scan_ticks) <= 0).any() or
                self.coverage.shape != (k,) or not np.isfinite(self.coverage).all() or
                np.any((self.coverage < 0) | (self.coverage > 1)) or
                any(a.shape != (k, *SHAPE) for a in (self.height, self.wall, self.roof))):
            raise ValueError('Inconsistent scan timestamps, coverage or map dimensions')
        if self.hard and (self.mover.shape != (n, 3) or self.traffic.shape != (k, *SHAPE) or
                          self.wait.shape != (n,) or not np.isfinite(self.mover).all()):
            raise ValueError('Inconsistent carrier pose, yield state or traffic scan dimensions')
        self.wall = self.wall.astype(bool, copy=False)
        self.roof = self.roof.astype(bool, copy=False)
        self.last = n - 1
        # Follow the initial eastbound approach through the last riser and
        # continue for half a metre, so the hind feet can clear the stairs.
        self.entry = self.crossing(EDGE - .3)
        self.exit = self.crossing(LANDING + .58)
        # The protected controller can stop just short of the scoring line.
        # Switch to the wide shot as soon as the first landing pause starts.
        if self.hard:
            pauses = np.flatnonzero(self.wait & (self.q[:, 0] >= LANDING))
            if len(pauses):
                self.exit = min(self.exit, int(pauses[0]))
        if not self.exit:
            raise ValueError('This replay expects the initial eastbound approach')
        self.gate = (self.last, self.last)
        under = np.flatnonzero((self.q[:, 0] > 1.35) & (self.q[:, 0] < 3.52)
                              & (self.q[:, 1] >= 5.2) & (self.q[:, 1] < 6.07))
        if under.size and under[0] > self.exit and self.q[under[0], 1] > self.q[under[-1], 1]:
            self.gate = (max(self.exit, int(under[0])-85), min(self.last, int(under[-1])+85))
        self.crossing_end = self.exit
        if self.hard:
            # One crossing on the upper landing. Keep the approach, short
            # rechecks and resumption at 1x. Never replay a pause synthetically.
            delayed = np.flatnonzero(self.wait)
            if len(delayed):
                self.crossing_end = max(self.exit, min(int(delayed[-1])+100,
                                                       self.exit+13*HZ, self.gate[0]))
            self.wait_seconds = np.cumsum(self.wait)/HZ
        self.middle = self.crossing(EDGE + (STEPS/2 - .60)*TREAD)
        self.focus = np.stack([smooth(x, 14) for x in self.q[:, :3].T], axis=1)
        self.wide = np.stack([smooth(x, 42) for x in self.q[:, :3].T], axis=1)
        self.profile = graph(self.q[:, 2], self.ground, self.exit, self.last)
        self.path = [(round(x*MAP[0]/WIDTH), round(MAP[1]-y*MAP[1]/HEIGHT))
                     for x, y in self.q[:, :2]]

    def crossing(self, x):
        hits = np.flatnonzero(self.q[:, 0] >= x)
        return int(hits[0]) if len(hits) else self.last

    def at(self, tick):
        return int(self.scan_ticks.searchsorted(tick, side='right'))-1

    def target(self, tick):
        index = self.goals[:, 0].searchsorted(tick/HZ, side='right')-1
        return self.goals[index] if index >= 0 else None

    def timeline(self):
        """Use actual samples, recording the exact playback ratio at each cut."""
        # Preserve the entire staircase at real speed. Compress long approaches
        # separately, stopping well short of first front-foot contact.
        start = max(0, self.entry - 4*HZ)
        approach = max(2, 2*round(start/(4*HZ)))
        if approach == 2:
            start = 0
        split = self.crossing_end
        segments = [(0, start, approach), (start, split, 2)]
        budget = max(14, 39-(split-start)/HZ-start/(approach*FPS))
        lo, hi = self.gate
        stride = max(2, round((self.last-split-(hi-lo))/(FPS*max(10., budget-(hi-lo)/HZ))))
        segments.extend([(split, lo, stride), (lo, hi, 2), (hi, self.last, stride)])
        for lo, hi, step in segments:
            for tick in range(lo, hi, step):
                yield tick, step / 2
        yield self.last, 0.


def graph(z, floor, split, end):
    """Profile in elapsed simulation seconds. Both curves share world z=0."""
    limit = np.ceil(max(.5, float(z.max()))*5.)/5.
    graphs = []
    for stop in (split, end):
        # The chart span is fixed throughout each shot. Only past samples are drawn.
        x = np.rint(np.linspace(0, 1, stop+1)*1008 + 104).astype(int)
        base = np.rint(1019 - 114*z[:stop+1]/limit).astype(int)
        ground = np.rint(1019 - 114*floor[:stop+1]/limit).astype(int)
        graphs.append((list(zip(x.tolist(), base.tolist())),
                       list(zip(x.tolist(), ground.tolist())), limit, stop))
    return graphs


def visual_model(riser, seed=41, hard=False):
    model = build(visual=True, riser=riser, seed=seed, hard=hard)
    palette = model.geom_rgba.copy()
    studio(model)
    model.geom_rgba[:] = palette
    model.material('gray').rgba[:3] = (.07, .59, .62)
    model.material('metal').rgba[:3] = (.65, .69, .73)
    model.material('slab').rgba[:3] = (.81, .79, .74)
    model.vis.headlight.ambient[:] = (.43, .47, .57)
    model.vis.headlight.diffuse[:] = (.15, .16, .18)
    model.vis.global_.fovy = 32.
    model.vis.quality.shadowsize = 3072
    model.vis.quality.offsamples = 4
    model.vis.global_.offwidth, model.vis.global_.offheight = VIEW
    return model


def shot(r, m, d, opt, tr, tick, final=False):
    d.qpos[:] = tr.q[tick]
    if tr.hard:
        d.mocap_pos[0] = tr.mover[tick]
    mj.mj_forward(m, d)
    gate = tr.gate[0] <= tick < tr.gate[1]
    encounter = tr.exit <= tick < tr.crossing_end
    if tr.hard:
        # In the chase view the suspended clusters would eclipse the Go2.
        # Fade only those between the viewing direction and the subject.
        ids = m.geom_group == 1
        m.geom_rgba[ids, 3] = 1.
        if not (final or gate or encounter) and tick >= tr.exit:
            target = tr.wide[tick, :2] - [0., .36]
            distance = np.linalg.norm(m.geom_pos[ids, :2]-target, axis=1)
            m.geom_rgba[ids, 3] = np.clip((distance-.94)/.62, .075, 1.)
    if final:
        cam = camera((WIDTH/2, HEIGHT/2, .53), 85., -55., 29., True)
        radius = 12.
    elif gate:
        x, y, _ = tr.focus[tick]
        cam = camera((x, y-.03, .245), 0., -2.8, 1.58)
        radius = 3.1
    elif encounter:
        # Fixed sightline down the crossing. The car drives across the shot.
        cam = camera((8.08, 2.15, tr.riser*STEPS+.265), 96., -14., 3.60)
        radius = 4.5
    elif tick < tr.exit:
        # A side camera moving behind the near guard wall. Its near plane
        # keeps the foreground out of the shot without changing any geoms.
        cam = camera(tr.focus[tick]+[.165, 0., -.057], 69., -12., 1.73)
        radius = 3.55
    else:
        cam = camera(tr.wide[tick]+[0., .12, -.065], 90., -61., 5.75)
        radius = 6.8
    m.vis.map.znear = (.89 if tick < tr.exit and not final else .045) / m.stat.extent
    if encounter:
        m.vis.map.znear = 1.42/m.stat.extent
    elif gate and tr.hard:
        m.vis.map.znear = .81/m.stat.extent
    m.vis.map.shadowclip = radius/m.stat.extent
    m.vis.map.fogstart = 7. / m.stat.extent if not final else 4.
    m.vis.map.fogend = 16. / m.stat.extent if not final else 8.
    # The gate shot is a labelled cutaway. Hide the near jamb for this shot
    # alone. The orange lintel, its underside and the far jamb remain visible.
    m.geom('gate_left').rgba[3] = float(not gate)
    if tr.hard:
        m.geom('south').rgba[3] = float(not encounter)
    r.update_scene(d, cam, scene_option=opt)
    if final:
        for eye in r.scene.camera:
            eye.frustum_bottom, eye.frustum_top = -5.85, 5.85
    if encounter:
        r.scene.lights[0].ambient[:] = [.57, .64, .73]
        illuminate(r, cam, 6., [-.38, .66, -1.], [.62, .50, .37])
    elif tr.hard and tick >= tr.crossing_end and not (final or gate):
        r.scene.lights[0].ambient[:] = [.55, .61, .71]
        illuminate(r, cam, radius*1.25, [-.38, .66, -1.], [.64, .55, .42])
    elif gate:
        r.scene.lights[0].ambient[:] = [.55, .58, .68]
        illuminate(r, cam, radius*1.25, [.44, .63, -1.], [.66, .60, .45])
    else:
        illuminate(r, cam, radius*1.25, [-.38, .66, -1.], [.82, .72, .57])
    rgb = r.render()
    # Off-board background is confined to the exterior of the simulated room.
    rgb[(rgb == 0).all(axis=2)] = [188, 209, 225]
    return Image.fromarray(rgb)


def palette(z):
    a = np.clip(z, 0., 1.)[..., None]*2
    return (HEIGHTS[0] + np.minimum(a, 1.)*(HEIGHTS[1]-HEIGHTS[0]) +
            np.maximum(a-1., 0.)*(HEIGHTS[2]-HEIGHTS[1])).astype('u1')


def marker(draw, xy, q):
    x, y = xy
    w, i, j, k = q[3:7]
    yaw = np.arctan2(2*(w*k+i*j), 1-2*(j*j+k*k))
    a, b = np.cos(yaw), np.sin(yaw)
    shape = [(x+u*a-v*b, y-u*b-v*a) for u,v in [(17,0), (-12,12), (-7,0), (-12,-12)]]
    draw.polygon(shape, GOLD, NAVY, width=2)


def raster(tr, idx):
    pixels = np.full((*SHAPE, 3), UNSEEN, 'u1')
    if idx >= 0:
        z = tr.height[idx]
        mask = np.isfinite(z)
        pixels[mask] = palette(z[mask]/(STEPS*tr.riser))
        pixels[tr.wall[idx]] = WALL
        pixels[tr.roof[idx]] = ROOF
        if tr.hard:
            # The display intentionally uses the latest measured hits only,
            # never a ground-truth cart footprint or persistence across scans.
            pixels[tr.traffic[idx]] = TRAFFIC
    im = Image.fromarray(pixels[::-1]).resize(MAP, Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(im, 'RGBA')
    # 1 m drafting grid. Width and height need not be integer metres.
    for x in range(0, MAP[0], round(MAP[0]/WIDTH)):
        draw.line((x, 0, x, MAP[1]), (198, 230, 246, 23))
    for y in range(MAP[1], 0, -round(MAP[1]/HEIGHT)):
        draw.line((0, y, MAP[0], y), (198, 230, 246, 23))
    if tr.hard and idx >= 0 and tr.traffic[idx].any():
        # Thin sighting ring centered on the observed cluster to keep it
        # legible at video scale. It marks a detection, not an occupied area.
        rows, cols = np.nonzero(tr.traffic[idx])
        x = (cols.min()+cols.max()+1)*MAP[0]/(2*SHAPE[1])
        y = MAP[1]-(rows.min()+rows.max()+1)*MAP[1]/(2*SHAPE[0])
        radius = 7+np.hypot(np.ptp(rows)+1, np.ptp(cols)+1)*MAP[0]/(2*SHAPE[1])
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=TRAFFIC, width=2)
    return im


def map_view(tile, tr, tick):
    im = tile.copy()
    draw = ImageDraw.Draw(im)
    # Draw the full history between selected video frames, including turns.
    if tick:
        draw.line(tr.path[:tick+1], NAVY, width=6, joint='curve')
        draw.line(tr.path[:tick+1], GOLD, width=3, joint='curve')
    dot(draw, *tr.path[0], 6, NAVY, GOLD, 2)
    goal = tr.target(tick)
    if goal is not None and tick < tr.last:
        x, y = goal[1]*MAP[0]/WIDTH, MAP[1]*(1-goal[2]/HEIGHT)
        draw.polygon([(x, y-10), (x+10, y), (x, y+10), (x-10, y)], WHITE, NAVY, 3)
    marker(draw, tr.path[tick], tr.q[tick])
    return im


def rule(draw, x, y, color, value):
    draw.line((x, y, x+26, y), color, 4)
    text(draw, x+38, y, value, 21, SUB)


def backdrop(tr):
    out = Image.new('RGB', (W,H), NAVY)
    dr = ImageDraw.Draw(out)
    text(dr, X0, 53, 'Go2', 41, MINT, bold=True)
    dr.line((164, 34, 164, 71), '#4c6977', 2)
    text(dr, 196, 53, '动态避障与激光建图' if tr.hard else '阶梯通行与激光建图', 34, WHITE, bold=True)
    text(dr, 617, 55, 'MuJoCo 物理仿真', 23, SUB)
    text(dr, 1516, 54, '仿真时间', 21, SUB)
    dr.line((X0, 95, W-X0, 95), RULE, 2)
    text(dr, X1, 129, '激光高程地图', 25, WHITE, bold=True)
    text(dr, W-X0, 130, f'{WIDTH:g} × {HEIGHT:g} m     /     {RES*100:g} cm 栅格', 20, SUB, 'rm')
    text(dr, X1, 740, '地面高程', 20, SUB)
    text(dr, 1297, 740, '0', 20, WHITE, 'rm')
    bar = Image.fromarray(palette(np.linspace(0,1,166)[None, :])).resize((166, 12))
    out.paste(bar, (1309, 734))
    text(dr, 1486, 740, f'{100*tr.riser*STEPS:g} cm', 20, WHITE)
    dr.line((1719, 735, 1719, 745, 1819, 745, 1819, 735), WHITE, 2)
    text(dr, 1872, 740, '2 m', 18, WHITE, 'rm')
    legend = ((X1, UNSEEN, '未观测'), (1312, WALL, '墙体与碎块'), (1512, ROOF, '上方障碍'))
    if tr.hard:
        legend = ((X1, UNSEEN, '未观测'), (1277, WALL, '墙体与碎块'),
                  (1439, ROOF, '上方障碍'), (1581, TRAFFIC, '动态障碍'))
    for x, color, label in legend:
        dr.rectangle((x, 777, x+15, 792), color, outline=SUB if color==UNSEEN else None)
        text(dr, x+28, 784, label, 20, SUB)
    rule(dr, 1719, 784, GOLD, '行走轨迹')
    dr.line((X0, 831, W-X0, 831), RULE, 2)
    rule(dr, X0, 866, MINT, '基座高度')
    rule(dr, 350, 866, '#84add3', '地面高度')
    text(dr, X0+VIEW[0], 866, '沿途高度变化', 20, SUB, 'rm')
    text(dr, X1, 866, '地面覆盖率', 22, WHITE, bold=True)
    return out


def axes(dr, x, y, right, limit, stop, coverage=False):
    for frac in (0., .5, 1.):
        yi = y-round(114*frac)
        dr.line((x, yi, right, yi), RULE)
        label = f'{frac:.0%}' if coverage else f'{frac*limit*100:.0f}'
        text(dr, x-11, yi, label, 16, SUB, 'rm')
    for i in range(5):
        at = x+round((right-x)*i/4)
        dr.line((at, y-114, at, y), RULE)
        text(dr, at, y+26, f'{stop/HZ*i/4:.1f} s', 16, SUB, 'rm' if i==4 else 'mm')


def charts(out, tr, tick, idx, final):
    dr = ImageDraw.Draw(out)
    base, ground, scale, stop = tr.profile[int(tick >= tr.exit or final)]
    axes(dr, 104, 1019, 1112, scale, stop)
    for curve, value, x, color in ((ground, tr.ground[tick], 490, '#84add3'),
                                   (base, tr.q[tick, 2], 190, MINT)):
        text(dr, x, 866, f'{value*100:.1f} cm', 24, color, bold=True)
        if tick:
            dr.line(curve[:tick+1], color, width=3, joint='curve')
        dot(dr, *curve[tick], 5, color, WHITE, 1)
    axes(dr, 1227, 1019, 1869, 1., stop, coverage=True)
    text(dr, 1872, 866, f'累计扫描  {idx+1} 帧', 20, SUB, 'rm')
    if idx >= 0:
        text(dr, 1290, 866, f'{tr.coverage[idx]:.2%}', 27, MINT, bold=True)
        # Zero-order hold matches the last scan shown in the map panel.
        line = []
        last = 1019
        for t, c in zip(tr.scan_ticks[:idx+1], tr.coverage[:idx+1]):
            x = 1227+round(642*int(t)/stop)
            y = 1019-round(114*float(c))
            line.extend([(x, last), (x, y)])
            last = y
        x = 1227+round(642*tick/stop)
        line.append((x, last))
        dr.polygon(line+[(x, 1019)], '#174748')
        dr.line(line, MINT, width=3, joint='curve')
        dot(dr, x, last, 5, MINT, WHITE, 1)


def compose(bg, view, tile, tr, tick, idx, speed):
    final = speed == 0
    out = bg.copy()
    out.paste(view, (X0, Y))
    out.paste(map_view(tile, tr, tick), (X1, Y))
    dr = ImageDraw.Draw(out)
    if final:
        phase, detail = '场景全览', '扫描结束时的地图与轨迹'
    elif tr.gate[0] <= tick < tr.gate[1]:
        phase, detail = '低姿穿行', '侧视剖面     /     梁下净高 35.4 cm'
    elif tr.exit <= tick < tr.crossing_end:
        phase = '停车让行' if tr.wait[tick] else '恢复行进' if tr.wait_seconds[tick] > 0 else '接近交叉口'
        scan_label = '红圈标记本次扫描命中的小车' if idx >= 0 and tr.traffic[idx].any() else '本次扫描未命中小车'
        detail = f'侧视剖面     /     累计让行 {tr.wait_seconds[tick]:.2f} s     /     {scan_label}'
    elif tick >= tr.exit:
        goal = tr.target(tick)
        if goal is None:
            phase, detail = '平台行进', '俯视跟随'
        else:
            phase = '自主返航' if goal[3] else '前沿探索'
            detail = '白色菱形为当前目标点'
            if tr.hard:
                detail += '     /     近处顶障半透明'
    else:
        phase = '接近楼梯' if tick < tr.entry else '攀登楼梯'
        if tr.support is not None and tick >= tr.entry:
            touched = tr.support[:tick+1].any(axis=(0,2)).sum()
            phase += f'    已踏上 {touched} / {STEPS} 级'
        detail = f'{STEPS} 级台阶     /     每级高 {100*tr.riser:g} cm     /     踏面深 {100*TREAD:g} cm'
    waiting = tr.hard and tr.wait[tick]
    if waiting and not final:
        phase = '停车让行'
    text(dr, X0, 129, phase, 26, '#ff8590' if waiting else WHITE, bold=True)
    text(dr, X0+VIEW[0], 130, detail, 20, SUB, 'rm')
    stamp = '定格' if final else '原速' if speed == 1 else f'{speed:g} ×'
    text(dr, 1462, 54, stamp, 26, MINT, 'rm', True)
    text(dr, 1872, 53, f'{tick//3000:02}:{tick%3000/HZ:05.2f}', 35, WHITE, 'rm', True)
    charts(out, tr, tick, idx, final)
    return out


def movie(trace, out, stills=False):
    tr = Trace(trace)
    out.mkdir(parents=True, exist_ok=True)
    m = visual_model(tr.riser, tr.seed, tr.hard)
    d, opt = mj.MjData(m), mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]
    bg = backdrop(tr)
    sequence = list(tr.timeline())
    targets = {0: 'start', tr.middle: 'stairs', (tr.exit+tr.last)//2: 'mapping',
               tr.last: 'overview'}
    if tr.gate[0] < tr.gate[1]:
        targets[sum(tr.gate)//2] = 'gate'
    if tr.hard:
        # The standalone perspective uses all opaque geometry, including roofs.
        tick = tr.last
        if np.any(tr.wait):
            waiting = np.flatnonzero(tr.wait)
            delta = tr.mover[waiting, :2]-tr.q[waiting, :2]
            # Show the vehicle crossing the robot's heading, even if the
            # closest approach happens later when the vehicle has parked.
            tick = int(waiting[np.argmin(np.abs(delta[:, 1]))])
            targets[tick] = 'yield'
        d.qpos[:] = tr.q[tick]
        d.mocap_pos[0] = tr.mover[tick]
        still(m, d, opt, camera((WIDTH/2, HEIGHT/2, .02), 70., -39., 24.5),
              out/'scene.png', 15.)
        m.vis.quality.offsamples = 4
        m.vis.global_.offwidth, m.vis.global_.offheight = VIEW
    shots = {min(sequence, key=lambda item: abs(item[0]-t))[0]: tag for t, tag in targets.items()}
    path = out/'terrace.mp4'
    tmp = out/'terrace.tmp.mp4'
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-threads', '4',
           '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '21' if tr.hard else '15',
           *(['-maxrate', '1750k', '-bufsize', '2800k'] if tr.hard else []), '-movflags', '+faststart', str(tmp)]
    hold = 3*FPS
    count, cached = 0, None
    with mj.Renderer(m, VIEW[1], VIEW[0], max_geom=m.ngeom+128) as r:
        proc = None if stills else subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for tick, speed in sequence:
                if stills and tick not in shots:
                    continue
                idx = tr.at(tick)
                if cached != idx:
                    tile, cached = raster(tr, idx), idx
                view = shot(r, m, d, opt, tr, tick, speed == 0.)
                im = compose(bg, view, tile, tr, tick, idx, speed)
                if tick in shots:
                    im.save(out/f'{shots[tick]}.png')
                    print(shots[tick], 't =', tick/HZ, 'scan =', idx, flush=True)
                if proc:
                    rgb = im.tobytes()
                    for _ in range(hold if speed == 0 else 1):
                        proc.stdin.write(rgb)
                        count += 1
        finally:
            if proc:
                proc.stdin.close()
                proc.wait()
    if proc:
        if proc.returncode:
            raise RuntimeError('ffmpeg failed')
        tmp.replace(path)
        info = dict(fps=FPS, frames=count, duration_s=count/FPS, still_hold_s=hold/FPS,
                    source_hz=HZ, last_tick=tr.last, scans=len(tr.scan_ticks),
                    coverage=float(tr.coverage[-1]), riser_m=tr.riser,
                    shots=shots, speed_segments=[dict(tick=t, speed=s) for i,(t,s) in enumerate(sequence)
                                               if not i or s != sequence[i-1][1]])
        if tr.hard:
            info.update(hard=True, wait_s=float(tr.wait_seconds[-1]), traffic_scans=int(
                tr.traffic.any(axis=(1, 2)).sum()))
        (out/'movie.json').write_text(json.dumps(info, indent=2)+'\n')
        print(path, info, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stills', action='store_true', help='Only render the selected frames')
    movie(**vars(parser.parse_args()))
