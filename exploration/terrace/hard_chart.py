"""Render the paired Go2 hard course results for a Chinese classroom slide."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

from ..movie import text

ROOT = Path('runs/yaoqi/terrace/hardbench')
METHODS = {
    ('frontier', 'rule'): '增益前沿 + 规则下蹲',
    ('frontier', 'fig3'): '增益前沿 + 微调策略',
    ('nearest', 'fig3'): '最近前沿 + 微调策略',
    ('frontier', 'original'): '增益前沿 + 原策略',
    ('unaware', 'fig3'): '增益前沿 + 微调策略（不避车）',
}
VALIDATION = {
    ('frontier', 'rule'): '增益前沿 + 规则下蹲',
    ('frontier', 'guarded'): '增益前沿 + 微调策略与保护',
    ('frontier', 'fig3'): '增益前沿 + 微调策略',
    ('nearest', 'fig3'): '最近前沿 + 微调策略',
}
INK, SUB, RULE = '#102d40', '#4c6878', '#d6e4e9'
TEAL, BLUE, PALE = '#007969', '#2b6898', '#93c6eb'
KEY = {
    'returned': ('返', '返航', TEAL, '#ffffff'),
    'roof_hits': ('顶', '触顶', '#fce1b6', '#874502'),
    'wall_hits': ('墙', '撞墙', '#dedcf9', '#50398c'),
    'traffic_contacts': ('车', '碰车', '#ffdad2', '#a03424'),
    'no_return_path': ('路', '无返航路径', '#e0e8ed', '#405d71'),
    'fall': ('摔', '失稳', '#9a344d', '#ffffff'),
}


def outcome(trial):
    # A base-to-wall hit is also a body_contact. Count it once by obstacle.
    hits = [key for key, field in (('roof_hits', 'roof_ticks'),
                                   ('wall_hits', 'wall_ticks'),
                                   ('traffic_contacts', 'traffic_ticks'))
            if int(trial[field]) > 0]
    if len(hits) > 1:
        raise ValueError('This slide expects one obstacle category per trial')
    result = hits[0] if hits else trial['result']
    if result not in KEY or trial['hard'] != 'True':
        raise ValueError(f'Unexpected hard-course outcome: {result}')
    return result


def load(root, validation=False):
    with (root / 'trials.csv').open(encoding='utf-8', newline='') as handle:
        trials = list(csv.DictReader(handle))
    data = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    summary = {(r['mode'], r['policy']): r for r in data}
    seeds = sorted({int(r['seed']) for r in trials})
    methods, n = (VALIDATION, 20) if validation else (METHODS, 10)
    if len(seeds) != n or set(summary) != set(methods) or len(trials) != n*len(methods):
        raise ValueError(f'Expected a paired {len(methods)} by {n} hard-course benchmark')
    delays, outcomes = {}, {}
    for key, s in summary.items():
        rows = sorted((r for r in trials if (r['mode'], r['policy']) == key),
                      key=lambda r: int(r['seed']))
        if [int(r['seed']) for r in rows] != seeds or len(rows) != s['n']:
            raise ValueError(f'Seed mismatch for {key}')
        for row in rows:
            if validation and (row['guarded'] == 'True') != (key[1] == 'guarded'):
                raise ValueError('Guard settings do not match the policy label')
            delay = float(row['traffic_delay'])
            if delays.setdefault(row['seed'], delay) != delay:
                raise ValueError('The cart timing must be paired across methods')
            if float(row['riser_m']) != .09 or int(row['steps']) != 6:
                raise ValueError('Expected six 9 cm risers')
        outcomes[key] = [outcome(r) for r in rows]
        counts = Counter(outcomes[key])
        if s['falls'] != counts['fall']:
            raise ValueError(f'Inconsistent fall count for {key}')
        for metric in ('returned', 'roof_hits', 'wall_hits', 'traffic_contacts'):
            if s[metric] != counts[metric]:
                raise ValueError(f'Inconsistent {metric} summary for {key}')
        for metric, field in [('coverage_60s', 'coverage_60s'), ('final_coverage', 'coverage')]:
            if abs(mean(float(r[field]) for r in rows)-s[metric]) > 5.01e-7:
                raise ValueError(f'Inconsistent {metric} summary for {key}')
    return seeds, summary, outcomes, max(map(abs, delays.values()))


def render(root, out, validation=False):
    seeds, summary, outcomes, delay = load(root, validation)
    rule = summary['frontier', 'rule']
    ppo = summary['frontier', 'fig3']
    if validation:
        methods = VALIDATION
        guarded = summary['frontier', 'guarded']
        heading = (f'加入提前减速和净空保护后，微调策略的返航次数从 {ppo["returned"]} 次增至'
                   f' {guarded["returned"]} 次')
        note = (f'保护组触顶 {guarded["roof_hits"]} 次、碰车 {guarded["traffic_contacts"]} 次，'
                f'仍有 {guarded["falls"]} 次失稳。规则下蹲返航 {rule["returned"]} 次，'
                f'最终覆盖率为 {rule["final_coverage"]:.1%}。')
        badge = 'MuJoCo 独立验证     ·     20 组配对条件     ·     80 次试验'
        details = (f'同一场地设 6 级楼梯，每级高 9 cm。四种方法使用相同的 20 组碎石布局和小车通行时刻，'
                   f'通行时刻最多提前或延后 {delay:.3f} 秒。')
        x0, pitch, tile, coverage_x, span, row_h = 605, 41, 36, 1440, 124, 132
    else:
        methods = METHODS
        blind = summary['unaware', 'fig3']
        heading = f'采用增益前沿时，规则下蹲返航 {rule["returned"]} 次，微调策略返航 {ppo["returned"]} 次'
        note = f'增益前沿与微调策略配合避车功能，碰车次数从 {blind["traffic_contacts"]} 次降至 {ppo["traffic_contacts"]} 次。'
        badge = 'MuJoCo 物理仿真     ·     5 种方法     ·     50 次测试'
        details = (f'同一场地设 6 级楼梯，每级高 9 cm。五种方法使用相同的 10 组碎石布局和小车通行时刻，'
                   f'通行时刻最多提前或延后 {delay:.2f} 秒。')
        x0, pitch, tile, coverage_x, span, row_h = 638, 55, 46, 1230, 310, 106
    image = Image.new('RGB', (3840, 2160), '#ffffff')
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=26, color=INK, bold=False, align='lm', limit=None):
        text(draw, 2*x, 2*y, value, 2*size, color, align, bold,
             2*limit if limit else None)

    def box(x, y, w, h, color, r=0):
        draw.rounded_rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), 2*r, fill=color)

    box(0, 0, 1920, 212, INK)
    label(62, 44, 'Go2    /    复杂地形自主探索与建图', 26, '#96e4d7', True)
    label(1856, 44, badge, 25, '#c8dce6', align='rm')
    label(60, 107, heading, 52, '#ffffff', True, limit=1795)
    label(62, 175, details, 27, '#dbebf1', limit=1795)

    label(63, 265, '规划与运控', 29, bold=True)
    label(488, 265, '返航次数', 27, bold=True, align='mm')
    label(585 if validation else 613, 265, '逐次结果', 28, bold=True)
    label(x0+pitch*(len(seeds)-1)+tile//2, 265, '同列为同一组条件', 22, SUB, align='rm')
    label(coverage_x, 265, '平均地面覆盖率', 28, bold=True)
    label(63, 311, '方法下方列出未返航原因', 22, SUB)
    for j, seed in enumerate(seeds):
        label(x0+pitch*j, 311, str(seed), 21, SUB, align='mm')
    for j, (title, color) in enumerate([('60 秒', BLUE), ('结束时', PALE)]):
        if validation:
            box(1598+144*j, 302, 22, 16, color, 4)
        else:
            box(1230+145*j, 302, 22, 16, color, 4)
            label(1264+145*j, 311, title, 22, SUB)
    label(1694, 311, '60 秒', 22, SUB, align='rm')
    label(1854, 311, '结束时', 22, SUB, align='rm')
    box(60, 340, 1800, 2, RULE)

    for i, (key, name) in enumerate(methods.items()):
        s, results = summary[key], outcomes[key]
        y = 341+row_h//2+row_h*i
        if i == 0:
            box(42, y-row_h//2+2, 1836, row_h-4, '#eef9f6', 9)
        label(63, y-17, name, 28, INK, True, limit=328 if validation else 352)
        counts = Counter(results)
        reasons = '   '.join(f'{KEY[k][1]} {counts[k]} 次' for k in KEY if k != 'returned' and counts[k])
        label(63, y+22, reasons or '全部返航', 23, SUB, limit=328 if validation else 358)
        color = TEAL if s['returned'] else SUB
        label(488, y, f'{s["returned"]} / {s["n"]}', 36, color, True, 'mm')
        for j, result in enumerate(results):
            letter, _, bg, fg = KEY[result]
            cx = x0+j*pitch
            box(cx-tile//2, y-23, tile, 46, bg, 7)
            label(cx, y, letter, 22 if validation else 24, fg, True, 'mm')
        for metric, shade, top in [('coverage_60s', BLUE, y-19), ('final_coverage', PALE, y+4)]:
            box(coverage_x, top, span, 15, '#e8eff4', 3)
            box(coverage_x, top, round(span*s[metric]), 15, shade, 3)
        label(1694, y, f'{s["coverage_60s"]:.1%}', 32, BLUE, True, 'rm')
        label(1854, y, f'{s["final_coverage"]:.1%}', 32, INK, True, 'rm')
        box(60, y+row_h//2, 1800, 1, RULE)

    box(0, 892, 1920, 188, '#eff5f8')
    box(62, 920, 6, 35, TEAL)
    label(85, 937, note, 31, TEAL, True, limit=1760)
    label(63, 993, '每次限时 140 秒。返航要求完成探索并回到起点 0.4 米内。触顶、碰墙或碰车即终止，机身撞墙计入碰墙。', 24, SUB)
    label(63, 1037, '覆盖率为激光已观测的地面格占非墙体参考格的比例，采用仿真真值位姿。均值计入所有试验，提前结束的试验保留最后一次观测。', 24, SUB)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1920, 1080), Image.Resampling.LANCZOS).save(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', action='store_true', help='Render the 20 paired validation trials')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.root or (ROOT.parent/'validation' if args.validation else ROOT)
    render(root, args.out or root/'comparison.png', args.validation)
