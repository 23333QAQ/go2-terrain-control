"""Render synchronized exploration traces to a 1080p movie and a still."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dashboard import modes

STYLE = {'reactive': ('反应式避障', '#b66008'), 'nearest': ('最近前沿', '#3169b0'),
         'utility': ('效用前沿', '#8051ae'), 'gain': ('信息增益前沿', '#007d61')}
RESULT = {'budget': '到达时限', 'returned': '已返航', 'fall': '跌倒',
          'no_safe_start': '起点受阻', 'no_safe_return': '无法返航',
          'route_timeout': '行进超时'}
INK, TEAL, MUTE = '#10283d', '#007958', '#4b6579'
UNKNOWN, FLOOR, WALL = '#253f54', '#e4efef', '#071923'
ORANGE, LINE = '#ffae36', '#d2e0e5'
W, H, FPS = 1920, 1080, 20


class Layout:
    def __init__(self, names):
        self.four = len(names) == 4
        self.w, self.h = (444, 333) if self.four else (592, 444)
        gap = (1824 - self.w * len(names)) // (len(names) - 1)
        self.columns = [(48 + (self.w + gap) * i, *STYLE[mode])
                        for i, mode in enumerate(names)]
        self.chart = (125, 400+self.h, 1170, 991)
        self.table = [772+74*i if self.four else 872+64*i for i in range(len(names))]



@lru_cache(maxsize=None)
def font(size, bold):
    candidates = [
        ('/System/Library/Fonts/Hiragino Sans GB.ttc', 2 if bold else 0),
        ('/System/Library/Fonts/STHeiti Medium.ttc', 1),
        ('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', 0),
        ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 2),
    ]
    for path, index in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=index)
    raise FileNotFoundError('Install WenQuanYi Zen Hei or Noto Sans CJK')


def text(draw, x, y, value, size=24, color=INK, anchor='lm', bold=False, limit=None):
    if limit:
        while draw.textlength(value, font=font(size, bold)) > limit and size > 12:
            size -= 1
    draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)


def dot(draw, x, y, radius, color, outline=None, width=1):
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), color, outline, width)


def diamond(draw, x, y, r):
    draw.polygon([(x, y-r), (x+r, y), (x, y+r), (x-r, y)], 'white', '#cf6b0d',
                 width=max(2, round(r*.28)))


def dog(draw, x, y, yaw, scale=1):
    # Local +x points along the robot. The map's image y axis points south.
    a, b = scale*math.cos(yaw), scale*math.sin(yaw)
    pts = [(x+u*a-v*b, y-u*b-v*a) for u, v in [(15, 0), (-10, 9), (-6, 0), (-10, -9)]]
    draw.polygon(pts, ORANGE, INK, width=2*scale)


def clock(sec):
    return f'{int(sec)//60:02d}:{int(sec)%60:02d}'


def percent(value):
    if value == 1:
        return '100%'
    if value > .9999:
        return '>99.99%'
    return f'{value:.2%}'


class Trial:
    def __init__(self, path, seed, mode, layout):
        self.w, self.h = layout.w, layout.h
        self.metrics = json.loads((path / 'metrics.json').read_text())
        s = self.metrics
        if s['mode'] != mode or s['seed'] != seed:
            raise ValueError(f'Unexpected trial in {path}')
        with np.load(path / 'trace.npz', allow_pickle=False) as data:
            for key in ('time', 'coverage', 'distance', 'phase', 'pose', 'goal',
                        'offsets', 'cells', 'values', 'ranges', 'grid'):
                setattr(self, key, data[key])
        self.scale = self.w / s['width_m']
        if not math.isclose(self.scale, self.h / s['height_m']):
            raise ValueError('Expected a 4:3 map')
        self.pixels = Image.new('P', self.grid.shape[::-1])
        self.pixels.putpalette(b''.join(bytes.fromhex(c[1:]) for c in (UNKNOWN, FLOOR, WALL)))
        self.state = np.zeros_like(self.grid)
        self.index = -1
        self.xy = [(x*self.scale, self.h-y*self.scale) for x, y in self.pose[:, :2]]
        self.path = Image.new('RGBA', (self.w, self.h))
        self.angles = np.arange(0, self.ranges.shape[1], 15) * (2*np.pi/self.ranges.shape[1])
        self.curve = None

    def advance(self, t, color):
        """Apply every update in scan order, including all intervening measurements."""
        end = np.searchsorted(self.time, t+1e-8, side='right') - 1
        if end < self.index:
            raise ValueError('Replay must advance in chronological order')
        if end == self.index:
            return
        for j in range(self.index + 1, end + 1):
            section = slice(self.offsets[j], self.offsets[j+1])
            self.state.ravel()[self.cells[section]] = self.values[section]
        ImageDraw.Draw(self.path).line(self.xy[max(0, self.index):end+1], color, 3)
        self.index = end
        if end == len(self.time) - 1:
            if not np.array_equal(self.grid, self.state):
                raise ValueError('Replayed grid differs from final trace')

    def tile(self):
        i = self.index
        self.pixels.frombytes(self.state[::-1].tobytes())
        img = self.pixels.resize((self.w, self.h), Image.Resampling.NEAREST).convert('RGB')
        x, y = self.xy[i]
        yaw = self.pose[i, 2]
        d = ImageDraw.Draw(img, 'RGBA')
        for q in np.arange(5*self.scale, self.w, 5*self.scale):
            d.line((q, 0, q, self.h), (107, 151, 177, 42))
            d.line((0, q, self.w, q), (107, 151, 177, 42))
        if i < len(self.time)-1:
            for angle, r in zip(self.angles+yaw, self.ranges[i, ::15]*self.scale):
                d.line((x, y, x + r*math.cos(angle), y - r*math.sin(angle)), (1, 150, 124, 96), 2)
            if self.metrics['mode'] != 'reactive':
                gx, gy = self.goal[i] * self.scale
                diamond(d, gx, self.h-gy, 10)
        img.paste(self.path, (0, 0), self.path)
        dot(d, *self.xy[0], 7, 'white', '#096680', 3)
        dog(d, x, y, yaw)
        return img


def backdrop(s, speed, layout):
    h, w = layout.h, layout.w
    im = Image.new('RGB', (W, H), '#eff4f5')
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 120), INK)
    text(d, 48, 40, 'Go2', 42, '#6fe9c0', bold=True)
    text(d, 160, 40, '震后楼层探索与建图', 40, 'white', bold=True)
    subtitle = (f'地图 {s["seed"]}    /    {s["width_m"]:g} × {s["height_m"]:g} m    /    '
                '13 个房间    /    仿真位姿与二维激光雷达    /    同步回放')
    text(d, 48, 89, subtitle, 23, '#c2d4df', limit=1150)
    text(d, W-48, 41, f'仿真时间    /    {speed:g} 倍速', 23, '#c2d4df', 'rm')
    for x, name, color in layout.columns:
        d.rounded_rectangle((x, 148, x+w, 292+h), 14, 'white', LINE)
        dot(d, x+27, 180, 8, color)
        text(d, x+49, 180, name, 29, INK, bold=True, limit=w-240)
        text(d, x+15, 254+h, '覆盖率', 20, MUTE)
        text(d, x+w//2+8, 254+h, '已行走', 20, MUTE)
    for x, name, fill in [(48, '未知', UNKNOWN), (179, '空闲', FLOOR), (310, '障碍', WALL)]:
        d.rectangle((x, 310+h, x+20, 330+h), fill, '#7991a2')
        text(d, x+31, 320+h, name, 21, MUTE)
    dot(d, 448, 320+h, 8, 'white', '#096680', 3)
    text(d, 469, 320+h, '起点', 21, MUTE)
    diamond(d, 580, 320+h, 10)
    text(d, 603, 320+h, '前沿或返航目标', 21, MUTE)
    dog(d, 835, 320+h, 0)
    text(d, 861, 320+h, '机身朝向', 21, MUTE)
    text(d, 1872, 320+h, '北向上    /    网格间隔 5 m    /    激光仅显示 36 束', 21, MUTE, 'rm', limit=810)
    d.rounded_rectangle((48, 343+h, 1216, 1040), 13, 'white', LINE)
    text(d, 70, 369+h, '可达空间覆盖率', 24, bold=True)
    for i, (_, label, color) in enumerate(layout.columns):
        x = (416 if layout.four else 611) + i*190
        d.line((x, 369+h, x+28, 369+h), color, 5)
        text(d, x+38, 369+h, label, 19, MUTE)
    x0, y0, x1, y1 = layout.chart
    for p in ((0, .25, .5, .75, 1) if layout.four else (0, .5, 1)):
        y = y1-(y1-y0)*p
        d.line((x0, y, x1, y), LINE, 2)
        text(d, x0-9, y, f'{p:.0%}', 18, MUTE, 'rm')
    for n in range(5):
        text(d, x0+(x1-x0)*n/4, 1015, clock(n*s['budget_s']/4), 19, MUTE, 'mm')
    d.rounded_rectangle((1235, 343+h, 1872, 1040), 13, 'white', LINE)
    text(d, 1257, 372+h, '探索进度', 24, bold=True)
    text(d, 1624, 372+h, '首次达 95%', 20, MUTE, 'rm')
    text(d, 1848, 372+h, '返航完成时间', 20, MUTE, 'rm')
    for i, (_, label, color) in enumerate(layout.columns):
        y = layout.table[i]
        d.line((1257, y-32, 1848, y-32), LINE)
        text(d, 1257, y, label, 22, color, bold=True)
    text(d, 48, 1060, '覆盖率按起点连通、满足净空要求的可达栅格中正确标为空闲的比例计算。试验结束后保留末帧，曲线以虚线延续。', 19, MUTE)
    return im


def frame(bg, trials, t, budget, layout):
    h, w = layout.h, layout.w
    im = bg.copy()
    d = ImageDraw.Draw(im)
    text(d, 1872, 86, clock(t)+'  /  '+clock(budget), 33, 'white', 'rm', True)
    d.rectangle((0, 116, W*min(t/budget, 1.), 121), '#4cd2af')
    x0, y0, x1, y1 = layout.chart
    cx = x0+(x1-x0)*t/budget
    d.line((cx, y0, cx, y1), '#7592a2', 2)
    for j, (r, (x, _, color)) in enumerate(zip(trials, layout.columns)):
        r.advance(t, color)
        i, s = r.index, r.metrics
        ended = i == len(r.time)-1
        label = (RESULT.get(s['status'], '已终止') if ended else
                 ['探索中', '返航中', '停车中'][int(r.phase[i])])
        d.rounded_rectangle((x+w-164, 160, x+w-19, 200), 7, '#ecf2f5' if ended else '#e4f6ef')
        text(d, x+w-92, 180, label, 21, MUTE if ended else TEAL, 'mm', limit=136)
        im.paste(r.tile(), (x, 212))
        text(d, x+87, 253+h, percent(r.coverage[i]), 35, color, bold=True, limit=w//2-95)
        text(d, x+w-15, 253+h, f'{r.distance[i]:.1f} m', 30, INK, 'rm', True, limit=w//2-94)
        y = layout.table[j]
        when = s['first_95_s']
        hit = when is not None and when <= t+1e-8
        threshold = f'{when:.1f} s' if hit else '未达' if ended else '待达'
        back = (f'{s["elapsed_s"]:.1f} s' if ended and s['status']=='returned'
                else '无返航任务' if j==0 else '未返航' if ended else '返航中' if r.phase[i] else '探索中')
        text(d, 1624, y, threshold, 22, INK if hit else MUTE, 'rm')
        text(d, 1848, y, back, 22, TEAL if ended and s['status']=='returned' else MUTE, 'rm')
        if r.curve is None:
            r.curve = list(zip(x0+(x1-x0)*r.time/budget, y1-(y1-y0)*r.coverage))
        d.line(r.curve[:i+1], color, 4)
        px, py = r.curve[i]
        if ended:
            for a in range(round(px), round(cx), 13):
                d.line((a, py, min(a+7, cx), py), color, 3)
        dot(d, cx, py, 6, color, 'white', 2)
    return im


def build(out, seed):
    names = modes(out/str(seed))
    layout = Layout(names)
    trials = [Trial(out/str(seed)/mode, seed, mode, layout) for mode in names]
    budget = trials[0].metrics['budget_s']
    if not all(r.metrics['budget_s'] == budget for r in trials):
        raise ValueError('Playback requires the same simulation time limit')
    duration = 40
    bg = backdrop(trials[0].metrics, budget/duration, layout)
    tmp = out / 'comparison.tmp.mp4'
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
               'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-vcodec',
               'libx264', '-threads', '3', '-preset', 'veryfast', '-crf', '17',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
    still = min(600, budget)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(FPS*duration+1):
            t = i*budget/(FPS*duration)
            if t > still and (i-1)*budget/(FPS*duration) < still:
                frame(bg, trials, still, budget, layout).save(out/'comparison.png')
            im = frame(bg, trials, t, budget, layout)
            if t == still:
                im.save(out/'comparison.png')
            proc.stdin.write(im.tobytes())
        for _ in range(2*FPS-1):
            proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError(f'ffmpeg exited with {proc.returncode}')
    tmp.replace(out/'comparison.mp4')
    print(f'{out}/comparison.mp4 · {duration+2} s · {W} × {H}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/benchmark'))
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    build(args.out, args.seed)
