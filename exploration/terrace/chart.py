"""Create the course slide from the paired evaluation and stair trials."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from ..movie import text


INK, MUTED, GRID = '#142d41', '#4b667a', '#dbe6eb'
TEAL, CYAN, LIGHT = '#006c66', '#179c93', '#e2f6f3'
BLUE, RED = '#5279a0', '#b44034'
ROWS = {
    ('frontier', 'original'): '增益前沿 + 原策略',
    ('frontier', 'rule'): '增益前沿 + 规则下蹲',
    ('nearest', 'fig3'): '最近前沿 + 微调策略',
    ('frontier', 'fig3'): '增益前沿 + 微调策略',
}


def load(root):
    stairs = defaultdict(dict)
    with (root/'climb.csv').open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            runs = stairs[float(row['riser_m'])*100]
            if row['policy'] != 'fig3' or row['start_id'] in runs:
                raise ValueError('Expected unique starts for the Fig. 3 policy')
            runs[row['start_id']] = int(row['success'])
    if len(stairs) != 5 or any(set(k) != set(next(iter(stairs.values()))) for k in stairs.values()):
        raise ValueError('Expected five risers with paired starts')
    data = json.loads((root/'summary.json').read_text(encoding='utf-8'))
    methods = {(r['mode'], r['policy']): r for r in data}
    if methods.keys() != ROWS.keys() or len(set(r['n'] for r in data)) != 1:
        raise ValueError('Expected four paired planning and control methods')
    return sorted(stairs.items()), [methods[k] for k in ROWS]


def render(root, out):
    stairs, methods = load(root)
    _, rule, nearest, main = methods
    n_starts = len(stairs[0][1])
    scale = 2
    image = Image.new('RGB', (1600*scale, 850*scale), '#f0f5f6')
    draw = ImageDraw.Draw(image)

    def label(x, y, caption, size=20, color=INK, bold=False, anchor='lm', limit=None):
        text(draw, x*scale, y*scale, caption, size*scale, color, anchor, bold,
             limit*scale if limit else None)

    def rect(x1, y1, x2, y2, color, radius=0, border=None):
        draw.rounded_rectangle(tuple(v*scale for v in (x1, y1, x2, y2)),
                               radius*scale, fill=color, outline=border, width=scale)

    def line(x, y, u, v, color=GRID, width=1):
        draw.line((x*scale, y*scale, u*scale, v*scale), color, width*scale)

    rect(35, 27, 98, 90, TEAL, 16)
    for j in range(3):
        rect(47+j*14, 64-j*12, 59+j*14, 76, 'white', 1)
    label(120, 56, 'Go2 四足机器人  /  楼梯攀爬与自主建图', 37, bold=True)
    label(1555, 59, 'MuJoCo 物理仿真    ·    受限空间评测', 23, MUTED, anchor='rm')
    rect(34, 118, 628, 738, 'white', 22, GRID)
    rect(650, 118, 1566, 738, 'white', 22, GRID)

    label(65, 165, '六级楼梯攀爬成功率', 29, bold=True)
    label(65, 211, f'微调策略沿中线爬楼，每种级高均测试相同的 {n_starts} 个初始位姿。', 19, MUTED, limit=536)
    base, span = 542, 234
    for p in (0, .25, .5, .75, 1):
        y = base-p*span
        line(137, y, 596, y)
        label(124, y, f'{p:.0%}', 18, MUTED, anchor='rm')
    for i, (height, trials) in enumerate(stairs):
        count = sum(trials.values())
        rate = count/n_starts
        x, y = 185+90*i, base-rate*span
        if rate:
            rect(x-28, y, x+28, base, CYAN, 6)
            rect(x-28, max(y, base-7), x+28, base, CYAN)
        label(x, y-26, f'{rate:.0%}', 23, TEAL, True, 'mm')
        label(x, 571, f'{height:g}', 22, bold=True, anchor='mm')
    label(366, 610, '单级高度（cm）', 18, MUTED, anchor='mm')
    line(65, 636, 596, 636)
    for j, (height, runs) in enumerate(stairs[-2:]):
        label(65+252*j, 674, f'{height:g} cm 通过 {sum(runs.values())} / {len(runs)}', 22, TEAL, True)
    label(65, 710, '须在 26 秒内逐级踩上六级踏面并到达平台，机身不得触地。', 18, MUTED, limit=530)

    label(683, 165, '探索规划与运动控制对比', 29, bold=True)
    label(683, 211, f'各组在相同的 {main["n"]} 种碎块布局中，先爬楼梯（每级 7.5 cm），再自主探索并返航。', 19, MUTED)
    label(683, 266, '规划 + 运控', 20, MUTED, True)
    label(1115, 266, '60 秒平均地面覆盖率', 20, MUTED, True, 'mm')
    label(1348, 266, '完整返航', 20, MUTED, True, 'mm')
    label(1477, 266, '未返航原因', 20, MUTED, True, 'mm')
    rect(668, 526, 1548, 596, LIGHT, 10)
    low = min(80, 10*int(min(r['coverage_60s'] for r in methods)*10))
    xpos = lambda p: 938 + 230*(p-low)/(100-low)
    for k in range(5):
        pct = low+(100-low)*k/4
        x = xpos(pct)
        line(x, 323, x, 588, GRID)
        label(x, 302, f'{pct:g}%', 16, MUTED, anchor='mm')
    for i, (name, row) in enumerate(zip(ROWS.values(), methods)):
        y = 345+72*i
        accent = i == 3
        color = TEAL if accent else INK
        x = xpos(100*row['coverage_60s'])
        line(938, y, 1168, y, '#cedeeb', 2)
        rect(x-9, y-9, x+9, y+9, TEAL if accent else BLUE, 9, 'white')
        label(683, y, name, 21, color, accent, limit=227)
        label(1276, y, f'{row["coverage_60s"]:.2%}', 22, color, True, 'rm')
        label(1348, y, f'{row["returned"]} / {row["n"]}', 22, color, True, 'mm')
        reason = '—'
        if row['returned'] != row['n']:
            if row['falls'] == row['n'] - row['returned']:
                reason = f'{row["falls"]} 次失稳'
            elif row['roof_hits'] == row['n'] - row['returned']:
                reason = f'{row["roof_hits"]} 次触顶'
            else:
                reason = '其他'
        label(1477, y, reason, 20, MUTED if reason == '—' else RED, anchor='mm')
    line(683, 636, 1533, 636)
    delta = 100*(main['coverage_60s']-nearest['coverage_60s'])
    label(683, 674, f'同用微调策略，增益前沿的 60 秒覆盖率比最近前沿高 {delta:.1f} 个百分点。', 22, TEAL, True, limit=850)
    label(683, 710, f'增益前沿配合微调策略有 {main["falls"]} 次失稳，配合规则下蹲则有 {rule["returned"]} 次完整返航。', 18, MUTED)
    label(45, 780, '地面覆盖率按激光已观测的地面格占非墙体参考格的比例计算。建图使用仿真真值位姿和理想语义标签。', 20, MUTED)
    label(45, 817, '完整返航要求在 140 秒内完成探索并返回起点附近。60 秒覆盖率计入所有试验，包括未返航的试验。', 20, MUTED)
    out.parent.mkdir(exist_ok=True, parents=True)
    image.resize((1600, 850), Image.Resampling.LANCZOS).save(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/yaoqi/terrace'))
    parser.add_argument('--out', type=Path, default=Path('runs/yaoqi/terrace/chart/summary.png'))
    render(**vars(parser.parse_args()))
