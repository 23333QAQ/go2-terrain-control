"""Synchronize four exploration logs on the full common mission clock."""
import argparse
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .movie import (FPS, H, W, INK, LINE, MUTE, TEAL, UNKNOWN, WALL, FLOOR,
                    RESULT, Trial, clock, diamond, dog, dot, percent, text)

STYLES = (
    ('ik', 'IK · 联合选点', 'IK', '#ab5005'),
    ('frozen', '原 PPO · 联合选点', '原 PPO', '#235fa8'),
    ('gain', '微调 PPO · 联合选点', '微调 PPO', '#804299'),
    ('risk', '微调 PPO · 风险选点', '风险规划', '#007661'),
)
SPEED = 40
CHART = 122, 740, 975, 977
TABLE = (1080, 1310, 1475, 1624, 1847)
RED = '#ae3325'


class Layout:
    w, h = 444, 333
    columns = [48 + 460 * i for i in range(4)]


def palette():
    points = [[228, 239, 239], [247, 211, 134], [209, 113, 56]]
    colors = np.array([np.interp(np.linspace(0, 2, 253), [0, 1, 2], col)
                       for col in zip(*points)]).T.astype(np.uint8)
    base = b''.join(bytes.fromhex(c[1:]) for c in (UNKNOWN, FLOOR, WALL))
    return base + colors.tobytes()


class RoughTrial(Trial):
    def __init__(self, path, seed, mode):
        super().__init__(path, seed, mode, Layout)
        with np.load(path / 'trace.npz', allow_pickle=False) as data:
            elevation = data['elevation']
            self.work = data['work']
            q = data['q50']
        s = self.metrics
        if not (np.all(np.diff(self.time) > 0) and self.time[0] == 0
                and math.isclose(self.time[-1], s['elapsed_s'])
                and self.time[-1] <= s['budget_s']
                and math.isclose(self.coverage[-1], s['reachable_coverage'])
                and math.isclose(self.work[-1], s['work_j'])):
            raise ValueError(f'Inconsistent timestamps or final metrics at {path}')

        # The terminal instant can fall between lidar updates. Use the actual
        # time stamps, never index the 50 Hz trajectory as scan_number * 10.
        ticks = np.rint(50 * self.time).astype(int)
        if ticks[-1] != len(q) - 1 or not np.allclose(ticks * .02, self.time):
            raise ValueError(f'Invalid controller samples at {path}')
        angle = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 4]**2 + q[:, 5]**2), -1, 1)))
        square = np.r_[0., np.cumsum(angle[1:]**2)]
        self.rms = np.sqrt(square[ticks] / np.maximum(ticks, 1))
        if not math.isclose(self.rms[-1], s['tilt_rms_deg'], abs_tol=1e-5):
            raise ValueError(f'Tilt metrics disagree at {path}')

        # Static terrain. A final height value is shown only when the cell
        # has already been measured as free in the evolving occupancy map.
        scale = max(1e-9, s['scale'] * .07)
        self.colors = np.where(np.isfinite(elevation),
                               3 + np.rint(252 * np.clip(elevation / scale, 0, 1)),
                               1).astype(np.uint8)
        self.pixels.putpalette(palette())
        left, top, right, bottom = CHART
        self.curve = list(zip(left + (right-left)*self.time / s['budget_s'],
                              bottom - (bottom-top)*self.coverage))

    def tile(self):
        raw = self.state
        self.state = np.where(raw == 1, self.colors, raw).astype(np.uint8)
        try:
            return super().tile()
        finally:
            self.state = raw


def backdrop(s):
    image = Image.new('RGB', (W, H), '#eff4f5')
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, W, 117), INK)
    text(d, 48, 40, 'Go2', 42, '#6fe9c0', bold=True)
    text(d, 162, 40, '废墟楼层自主建图    /    四组同步回放', 38, 'white', bold=True)
    text(d, 48, 87, f'场景 {s["seed"]}    ·    {s["width_m"]:g} × {s["height_m"]:g} m    ·    '
         f'地面起伏最高 {7*s["scale"]:.1f} cm    ·    仿真位姿、二维激光与地面测高',
         23, '#c2d4df')
    text(d, 1872, 36, f'{SPEED} 倍速    /    仿真时间', 22, '#c2d4df', 'rm')

    for i, (_, name, _, color) in enumerate(STYLES):
        x = Layout.columns[i]
        d.rounded_rectangle((x, 141, x+444, 608), 12, 'white', LINE)
        dot(d, x+22, 172, 7, color)
        text(d, x+42, 172, name, 25, INK, bold=True, limit=280)
        text(d, x+14, 570, '覆盖率', 20, MUTE)
        text(d, x+248, 570, '里程', 20, MUTE)
    for x, name, color in [(48, '未知', UNKNOWN), (165, '障碍', WALL)]:
        d.rectangle((x, 628, x+20, 648), color, '#7895a5')
        text(d, x+31, 638, name, 21, MUTE)
    text(d, 286, 638, '地面高度  0', 21, MUTE)
    ramp = Image.frombytes('RGB', (253, 1), palette()[9:]).resize((153, 16))
    image.paste(ramp, (417, 630))
    d.rectangle((416, 629, 570, 646), outline='#8ca1ab')
    text(d, 585, 638, f'{s["scale"]*7:.1f} cm', 21, MUTE)
    dot(d, 740, 638, 8, 'white', '#096680', 3)
    text(d, 763, 638, '起点', 21, MUTE)
    diamond(d, 874, 638, 10)
    text(d, 895, 638, '目标', 21, MUTE)
    dog(d, 1005, 638, 0)
    text(d, 1031, 638, '机身朝向', 21, MUTE)
    text(d, 1872, 638, '北向上    /    网格间距 5 m    /    激光仅显示 36 束', 21, MUTE, 'rm')

    d.rounded_rectangle((48, 670, 1010, 1026), 12, 'white', LINE)
    text(d, 74, 704, '可达空间覆盖率', 24, bold=True)
    for i, (_, _, name, color) in enumerate(STYLES):
        x = 349 + i * 165
        d.line((x, 704, x+29, 704), color, 5)
        text(d, x+39, 704, name, 19, MUTE)
    left, top, right, bottom = CHART
    for level in (0, .25, .50, .75, 1.):
        y = bottom - level * (bottom-top)
        d.line((left, y, right, y), LINE, 2)
        text(d, left-9, y, f'{level:.0%}', 18, MUTE, 'rm')
    for i in range(6):
        x = left + (right-left)*i/5
        text(d, x, 1003, clock(s['budget_s']*i/5), 18, MUTE, 'mm')

    d.rounded_rectangle((1031, 670, 1872, 1026), 12, 'white', LINE)
    for x, title in zip(TABLE, ['方案', '首达 95%', '倾角 RMS', '机械功', '任务终止']):
        text(d, x, 704, title, 21, MUTE, 'lm' if x == TABLE[0] else 'rm')
    for i, (_, _, name, color) in enumerate(STYLES):
        y = 770 + 72*i
        d.line((1053, y-36, 1850, y-36), LINE, 2)
        dot(d, 1060, y, 6, color)
        text(d, TABLE[0], y, name, 22, color, bold=True)
    text(d, 48, 1054, '覆盖率按可达自由栅格计算。机械功累计各关节的功率绝对值。试验结束后，末帧定格，曲线以虚线延续至统一时限。', 20, MUTE)
    return image


def frame(bg, trials, t, budget):
    im = bg.copy()
    d = ImageDraw.Draw(im)
    text(d, 1872, 81, clock(t)+'  /  '+clock(budget), 33, 'white', 'rm', True)
    d.rectangle((0, 115, W*t/budget, 119), '#4cd2af')
    left, top, right, bottom = CHART
    now = left + (right-left) * t / budget
    d.line((now, top, now, bottom), '#7892a7', 2)
    for j, r in enumerate(trials):
        color = STYLES[j][-1]
        r.advance(t, color)
        i, s = r.index, r.metrics
        ended = i == len(r.time)-1
        status = s['status']
        label = (RESULT.get(status, '已终止') if ended else
                 ['探索中', '返航中', '停车中'][int(r.phase[i])])
        tint, ink = ('#ffe7e0', RED) if ended and status != 'returned' else (
            ('#d4f1e7', TEAL) if ended else ('#eaf1f4', MUTE))
        x = Layout.columns[j]
        d.rounded_rectangle((x+327, 151, x+431, 192), 7, tint)
        text(d, x+379, 172, label, 21, ink, 'mm', limit=96)
        im.paste(r.tile(), (x, 203))
        text(d, x+87, 569, percent(r.coverage[i]), 33, color, bold=True, limit=150)
        text(d, x+429, 569, f'{r.distance[i]:.1f} m', 28, INK, 'rm', True, limit=128)

        d.line(r.curve[:i+1], color, 4)
        px, py = r.curve[i]
        if ended:
            for a in range(round(px), round(now), 13):
                d.line((a, py, min(a+7, now), py), color, 3)
        dot(d, now, py, 6, color, 'white', 2)

        y = 770 + 72*j
        first = s['first_95_s']
        when = f'{first:.1f} s' if first is not None and first <= t else ('未达' if ended else '待达')
        stop = f'{label}  {r.time[-1]:.2f} s' if ended else label
        text(d, TABLE[1], y, when, 21, INK, 'rm')
        text(d, TABLE[2], y, f'{r.rms[i]:.2f}°', 23, INK, 'rm')
        text(d, TABLE[3], y, f'{r.work[i]/1000:.1f} kJ', 21, INK, 'rm')
        text(d, TABLE[4], y, stop, 21, ink, 'rm', limit=208)
    # Reveal the trade-off only after the last controller stops. No future
    # information from summaries is presented during any active run.
    if all(r.index == len(r.time)-1 for r in trials):
        base, risk = trials[2].metrics, trials[3].metrics
        extra = risk['travel_m'] - base['travel_m']
        d.rounded_rectangle((432, 804, 947, 947), 10, '#f1f6f6', LINE)
        text(d, 451, 830, '同一微调策略    /    起伏地面触足时间占比', 21, INK, bold=True)
        for i, (label, s) in enumerate([('联合选点', base), ('风险选点', risk)]):
            yy = 870 + 47*i
            color = STYLES[i+2][-1]
            text(d, 451, yy, label, 20, color)
            d.rectangle((550, yy-7, 710, yy+7), '#d8e3e7')
            d.rectangle((550, yy-7, 550+160*s['rough_fraction'], yy+7), color)
            text(d, 788, yy, f'{s["rough_fraction"]:.1%}', 20, color, 'rm', True)
        text(d, 859, 870, '里程变化', 18, MUTE, 'mm')
        text(d, 859, 916, f'{extra:+.1f} m', 23, INK, 'mm', True)
    return im


def load(root, seed):
    trials = [RoughTrial(root / str(seed) / mode, seed, mode)
              for mode, *_ in STYLES]
    for key in ('budget_s', 'width_m', 'height_m', 'scale', 'reachable_cells'):
        if len({r.metrics[key] for r in trials}) != 1:
            raise ValueError(f'Trials must have matching {key}')
    return trials


def build(root, seed):
    trials = load(root, seed)
    budget = trials[0].metrics['budget_s']
    bg = backdrop(trials[0].metrics)
    frames = round(budget * FPS / SPEED)
    hold = round(2.5 * FPS)
    tmp = root / 'comparison.tmp.mp4'
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
           'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-vcodec',
           'libx264', '-threads', '3', '-preset', 'veryfast', '-crf', '16',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(frames+1):
            t = i * budget / frames
            im = frame(bg, trials, t, budget)
            if i == round(.4 * frames):
                im.save(root / 'comparison.png')
            proc.stdin.write(im.tobytes())
        im.save(root / 'comparison-final.png')
        for _ in range(hold-1):
            proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError(f'ffmpeg exited with {proc.returncode}')
    tmp.replace(root / 'comparison.mp4')
    print(f'{root}/comparison.mp4   {(frames+hold)/FPS:g} s   {W} × {H}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/rough35'))
    parser.add_argument('--seed', type=int, default=221)
    args = parser.parse_args()
    build(args.out, args.seed)
