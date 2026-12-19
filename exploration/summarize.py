"""Audit paired runs before generating machine-readable tables and a figure."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from . import world
from .mapping import RES
from .movie import text, STYLE, INK, MUTE, TEAL
from .run import MODES
from .score import evaluate


def read(folder, mode, seed):
    trial = folder / str(seed) / mode
    s = json.loads((trial/'metrics.json').read_text())
    assert (mode,seed) == (s['mode'], s['seed'])
    with np.load(trial/'trace.npz',allow_pickle=False) as t:
        grid, clock, q, coverage = (t[k] for k in ('grid','time','q','coverage'))
        np.testing.assert_allclose(q[0,:2],world.START)
        # The rough-terrain safety check can trip between two laser scans.
        partial = s['status']=='fall' and 'control_steps' in s
        np.testing.assert_allclose(np.diff(clock[:-1] if partial else clock),.2,atol=1e-8)
        if partial:
            assert 0 < clock[-1]-clock[-2] <= .200001
        assert np.isfinite(q).all() and np.isfinite(coverage).all()
        assert 0<clock[-1]<=s['budget_s'] and abs(clock[-1]-s['elapsed_s'])<.001
        assert abs(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()-s['travel_m'])<.0051
        if s['status']=='returned':
            assert np.linalg.norm(q[-1,:2]-world.START) < (.35 if 'control_steps' in s else .3)
        offsets, cells, values = (t[k] for k in ['offsets','cells','values'])
        assert len(offsets) == len(clock)+1 and offsets[-1] == len(values) == len(cells)
        restored = np.zeros_like(grid)
        for a,b in zip(offsets[:-1], offsets[1:]):
            restored.ravel()[cells[a:b]] = values[a:b]
        np.testing.assert_array_equal(restored,grid)
        with Image.open(trial/'map.pgm') as pgm:
            np.testing.assert_array_equal(np.array(pgm)[::-1],np.array([205,254,0])[grid])
        for k,v in evaluate(grid, world.obstacles(seed), world.START, RES).items():
            assert abs(s[k]-v) < 1e-8
        for threshold in (90,95,99):
            ids = np.flatnonzero(coverage>=threshold/100)
            assert s[f'first_{threshold}_s'] == (round(clock[ids[0]],2) if len(ids) else None)
        curve = np.interp(np.arange(s['budget_s']+1), clock, coverage)
        for sec,v in s['coverage_at'].items():
            assert abs(curve[int(sec)]-v)<1e-8
    for name in ['coverage_at','travel_at']:
        for k,v in s.pop(name).items():
            s[f'{name}_{k}s'] = v
    return s, curve


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(root, curves, groups, seeds):
    im=Image.new('RGB',(1800,1020),'#f4f7f8')
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,1800,143),INK)
    text(d,54,49,'Go2   /   相同的时间里，哪种方法能更早看清楼层？',41,'white',bold=True)
    text(d,54,105,f'40 × 30 m   ·   13 个房间   ·   {len(seeds)} 组门洞变体   ·   每次限时 20 分钟   ·   仿真位姿与二维激光扫描',25,'#c7dfed')
    text(d,52,198,'可达自由区平均覆盖率',30,INK,bold=True)
    x0,x1,y0,y1=134,1060,265,851
    d.rectangle((x0,y0,x1,y1),'white')
    def at(sec):return x0+(x1-x0)*sec/1200
    def y(v):return y1-(y1-y0)*v
    for v in [0,.2,.4,.6,.8,1]:
        d.line((x0,y(v),x1,y(v)), '#d5e0e5',2)
        text(d,x0-14,y(v),f'{v:.0%}',21,MUTE,'rm')
    for s in [0,300,600,900,1200]:
        d.line((at(s),y0,at(s),y1),'#d5e0e5',1)
        text(d,at(s),y1+30,str(s//60),23,MUTE,'mm')
    text(d,x1,y1+67,'仿真时间（分钟）',20,MUTE,'rm')
    for i,mode in enumerate(MODES):
        label,color=STYLE[mode]
        line=np.mean(curves[mode],axis=0)
        d.line([(at(t),y(p)) for t,p in enumerate(line)],color,6,joint='curve')
        d.ellipse((at(600)-7,y(line[600])-7,at(600)+7,y(line[600])+7),color,'white',2)
        yy=357+i*115
        d.rounded_rectangle((1120,yy-44,1750,yy+44),9,'white')
        d.ellipse((1142,yy-8,1158,yy+8),color)
        text(d,1179,yy,label,25,color,bold=True)
        text(d,1495,yy,f'{line[600]:.1%}',27,color,'mm',bold=True)
        t90=[s['first_90_s'] for s in groups[mode]]
        value=f'{np.mean(t90):.1f} s' if None not in t90 else '未全达标'
        text(d,1727,yy,value,25,INK,'rm')
    text(d,1120,198,'同一批地图上的对照',30,INK,bold=True)
    for x,label,a in [(1142,'方法','lm'),(1495,'第 10 分钟','mm'),(1727,'首次到 90%','rm')]:
        text(d,x,268,label,21,MUTE,a)
    text(d,1120,798,'时间先按每次试验计算，再取平均。',22,MUTE)
    text(d,1120,837,'返航后沿用该次试验的最终地图。',22,MUTE)
    d.line((54,940,1746,940),'#c9d6dd',2)
    text(d,54,975,'覆盖率按半径 0.46 m 的圆盘从起点可达的自由格计算。地图真值仅用于离线评分，主通道为平地。',23,MUTE)
    im.save(root/'benchmark.png')


def main(root,seeds):
    groups,curves={},{}
    rows=[]
    for mode in MODES:
        groups[mode],curves[mode]=zip(*(read(root,mode,k) for k in seeds))
        rows.extend(groups[mode])
    assert len(set(seeds))==len(seeds)
    assert all(r['budget_s']==1200 for r in rows)
    for seed in seeds:
        assert len({r['reachable_cells'] for r in rows if r['seed']==seed})==1
    write_csv(root/'trials.csv',rows)
    summary=[]
    for mode,group in groups.items():
        stats={'mode':mode,'n':len(group),'returned':sum(r['status']=='returned' for r in group)}
        for k in ['coverage_at_300s','coverage_at_600s','coverage_at_900s','coverage_at_1200s',
                  'first_90_s','first_95_s','first_99_s','elapsed_s','travel_m',
                  'mean_coverage','observed_fraction','all_free_coverage','home_error_m']:
            values=[r[k] for r in group if r[k] is not None]
            full=len(values)==len(group)
            stats[k+'_mean']=np.mean(values) if full else None
            stats[k+'_sd']=np.std(values,ddof=1) if full and len(values)>1 else None
        summary.append(stats)
    write_csv(root/'summary.csv',summary)
    figure(root,curves,groups,seeds)
    print(f'{len(rows)} paired runs verified in {root}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/benchmark'))
    p.add_argument('--seeds',type=int,nargs='+',default=[101,102,103,104,105])
    args=p.parse_args()
    main(args.out,args.seeds)
