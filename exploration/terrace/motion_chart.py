"""Draw the paired 6 m Go2 locomotion comparisons from trials.csv."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path

from PIL import Image, ImageDraw

from exploration.movie import text

METHODS = {
    'high': '正常站高',
    'low': '固定下蹲 6 cm',
    'rule': '规则下蹲',
    'learned': '微调 PPO',
    'guarded': '微调 PPO + 净空保护',
    'legacy': '原策略 + 规则下蹲',
}
RISERS = (7.5, 9., 10.)
CLEARANCES = (37., 35.4, 34.)
COURSES = {
    'flat': [(0., 0.)],
    'stairs': [(r, 0.) for r in RISERS],
    'beam': [(0., c) for c in CLEARANCES],
    'mixed': list(product(RISERS, CLEARANCES)),
}
INK, SUB, GRID = '#102e42', '#496475', '#d7e4e9'
GREEN, BLUE = '#007869', '#375c93'
ORIGIN = Path(__file__).resolve().parents[2]/'results/yaoqi/terrace/motion_baselines'


def load(path):
    """Reject incomplete or duplicated runs before computing the denominators."""
    samples = defaultdict(dict)
    starts = {}
    with path.open('r', encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream):
            m, course = r['method'], r['course']
            h, c = float(r['riser_cm']), float(r['clearance_cm'])
            key, i = (m, course, h, c), int(r['start_id'])
            if m not in METHODS or (h, c) not in COURSES[course] or i in samples[key]:
                raise ValueError(f'Unexpected trial or duplicate: {key}, start {i}')
            pose = tuple(r.get(k) for k in ('start_x', 'start_y', 'yaw'))
            if starts.setdefault(i, pose) != pose:
                raise ValueError('Unpaired start pose')
            ok = int(r['success'])
            if ok != int(r['result'] == 'success'):
                raise ValueError(f'Inconsistent outcome: {key}, start {i}')
            if ok and (float(r['time_s']) > 30 or float(r['progress_m']) < 6 or
                       (h and int(r['steps']) != 6) or (c and int(r.get('entered_beam', 1)) != 1)):
                raise ValueError(f'Unverified success: {key}, start {i}')
            samples[key][i] = ok

    if len(starts) != 10:
        raise ValueError('Expected ten distinct starts')
    counts = {}
    for m in METHODS:
        for course, pairs in COURSES.items():
            for h, c in pairs:
                key = (m, course, h, c)
                if samples[key].keys() != starts.keys():
                    raise ValueError(f'Incomplete trials: {key}')
                counts[key] = sum(samples[key].values())
            counts[m, course] = sum(counts[m, course, h, c] for h, c in pairs)
    return counts


def render(root=ORIGIN, out=None):
    values = load(root/'trials.csv')
    canvas = Image.new('RGB', (3840, 2160), 'white')
    draw = ImageDraw.Draw(canvas)

    def label(x, y, caption, size=24, color=INK, bold=False, anchor='lm', limit=None):
        text(draw, 2*x, 2*y, str(caption), size*2, color, anchor, bold,
             2*limit if limit else None)

    def box(x, y, w, h, color, radius=0):
        draw.rounded_rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), radius*2, fill=color)

    def line(points, color, width=2):
        draw.line([(2*x, 2*y) for x, y in points], fill=color, width=2*width, joint='curve')

    def middle(x, y, value, size=24, color=INK, bold=False):
        label(x, y, value, size, color, bold, 'mm')

    box(0, 0, 1920, 206, INK)
    label(58, 39, 'Go2    /    复杂地形运动控制', 26, '#8ee8d7', True)
    label(55, 102, '先爬六级楼梯，再穿过低梁', 53, '#ffffff', True)
    label(58, 168, '同一台 Go2 在 MuJoCo 中从 10 个初始位姿出发，每次直行 6 m，限时 30 秒', 25, '#d3e5ee', limit=1000)

    # Side elevation illustrates the sequence, without implying a measured trace.
    stair = [(1115, 169), (1220, 169)]
    for step in range(6):
        y = 169-12*(step+1)
        stair.extend([(1220+40*step, y), (1260+40*step, y)])
    line(stair+[(1860, 97)], '#d1e1ed', 5)
    box(1593, 18, 158, 23, '#f5bb69', 3)
    for x, y in [(1157, 141), (1487, 71), (1788, 71)]:
        line([(x, y), (x+55, y)], '#84ddca', 4)
        line([(x+42, y-12), (x+55, y), (x+42, y+12)], '#84ddca', 4)
    line([(1672, 51), (1672, 88)], '#f5bb69', 2)
    for y in (51, 88):
        line([(1663, y), (1681, y)], '#f5bb69', 2)
    label(1138, 55, '单级 7.5 / 9 / 10 cm', 23, '#d3e5ee')
    middle(1671, 137, '梁下净空 37 / 35.4 / 34 cm', 23, '#ffd9a0')

    label(57, 252, '运控方法', 29, INK, True)
    label(57, 305, '共 960 次试验', 23, SUB)
    label(380, 252, '楼梯接低梁', 29, GREEN, True)
    label(380, 305, '每种方法 90 次', 23, SUB)
    label(844, 252, '按单级高度和梁下净空拆分', 27, INK, True)
    label(1452, 252, '每格 10 次', 22, SUB, anchor='rm')
    middle(1681, 252, '单项通过次数', 27, INK, True)
    for i, h in enumerate(RISERS):
        cx = 939+209*i
        middle(cx, 298, f'级高 {h:g} cm', 23, INK, True)
        for j, c in enumerate(CLEARANCES):
            middle(cx+62*(j-1), 335, f'{c:g}', 21, SUB)
    label(809, 335, '净空 (cm)', 19, SUB, anchor='rm')
    for i, (name, n) in enumerate([('平地', 10), ('楼梯', 30), ('低梁', 30)]):
        x = 1551+128*i
        middle(x, 298, name, 24, INK)
        middle(x, 335, f'{n} 次', 20, SUB)
    box(54, 360, 1812, 2, GRID)
    for i, (m, name) in enumerate(METHODS.items()):
        y = 402+82*i+(14 if m == 'legacy' else 0)
        color = BLUE if m == 'legacy' else GREEN if m == 'learned' else INK
        if m == 'legacy':
            box(42, y-43, 1836, 86, '#ecf2fa', 9)
        elif m == 'learned':
            box(42, y-40, 1836, 80, '#ebf8f5', 9)
        label(57, y, name, 27, color, True, limit=310)
        count = values[m, 'mixed']
        bar = BLUE if m == 'legacy' else GREEN if m == 'learned' else '#599491'
        box(380, y-11, 184, 22, '#e3ebef', 4)
        box(380, y-11, round(184*count/90), 22, bar, 4)
        label(675, y, f'{count}/90', 25, color, False, 'rm')
        label(809, y, f'{count/90:.1%}', 29, color, True, 'rm')
        for j, (h, c) in enumerate(COURSES['mixed']):
            cx = 939+209*(j//3)+62*((j%3)-1)
            n = values[m, 'mixed', h, c]
            tile = ('#f2f5f7', '#d4ebe7', '#a2d6cb', '#62bdab', '#258f80', GREEN)[(n+1)//2]
            box(cx-28, y-25, 56, 50, tile, 5)
            middle(cx, y, n, 25, 'white' if n >= 7 else INK if n else SUB, True)
        for j, course in enumerate(('flat', 'stairs', 'beam')):
            middle(1551+128*j, y, values[m, course], 28, color, True)
        if i < 5:
            box(54, y+41, 1812, 1, GRID)
    for x in (828, 1473):
        box(x, 275, 1, 595, GRID)

    box(0, 889, 1920, 191, '#f1f6f8')
    box(58, 914, 6, 36, GREEN)
    learned = values['learned', 'mixed']
    legacy = values['legacy', 'mixed']
    ten = sum(values['learned', 'mixed', 10., c] for c in CLEARANCES)
    label(82, 932, f'楼梯接低梁时，原策略配合规则下蹲通过 {legacy}/90 次。微调 PPO 在 7.5 和 9 cm 级高下通过 {learned-ten}/60 次，10 cm 时通过 {ten}/30 次。',
          30, GREEN, True, limit=1770)
    label(58, 988, '前五组共用同一套微调网络权重，只改变下蹲指令和净空保护。固定下蹲将参考腿长缩短 6 cm。最后一组使用原策略的独立权重。', 23, SUB)
    label(58, 1033, '所有方法使用理想高度探针。组合测试覆盖 3 种级高和 3 种净空的全部搭配，每格为同一组 10 个初始位姿中的成功次数。', 23, SUB)
    output = out or root/'validation.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.resize((1920, 1080), Image.Resampling.LANCZOS).save(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ORIGIN)
    parser.add_argument('--out', type=Path)
    render(**vars(parser.parse_args()))
