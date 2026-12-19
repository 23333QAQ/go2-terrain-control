"""Audit paired physical trials, then plot outcomes including every failure."""
import argparse
import io
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .movie import text, INK, MUTE, TEAL
from .rough_run import MODES
from .summarize import read, write_csv

STYLE = {
    'ik': ('原步态 + 信息增益', '#a75214'),
    'ik_risk': ('原步态 + 地形风险', '#996539'),
    'frozen': ('原 PPO + 信息增益', '#3467ac'),
    'frozen_risk': ('原 PPO + 地形风险', '#486385'),
    'nearest': ('微调 PPO + 最近前沿', '#625785'),
    'utility': ('微调 PPO + 效用前沿', '#167f9a'),
    'gain': ('微调 PPO + 信息增益', '#834eb1'),
    'risk': ('微调 PPO + 地形风险', '#00755a'),
    'seam': ('追加实验 · 板缝检测', '#ad344e'),
}
PLOT = ('ik','frozen','gain','risk','utility','seam')


def audit(root, seed, mode):
    s, curve = read(root, mode, seed)
    with np.load(root/str(seed)/mode/'trace.npz', allow_pickle=False) as t:
        n = s['control_steps']
        q, ts = t['q50'], t['time']
        assert q.shape == (n+1, 19) and np.isfinite(q).all()
        np.testing.assert_allclose(q[np.rint(ts*50).astype(int)], t['q'], atol=1e-10)
        assert abs(n*.02-ts[-1]) < 1e-7
        np.testing.assert_array_equal(np.isfinite(t['elevation']), t['grid']==1)
        tilt = np.degrees(np.arccos(np.clip(1-2*(q[1:,4]**2+q[1:,5]**2), -1, 1)))
        np.testing.assert_allclose(np.sqrt(np.mean(tilt**2)), s['tilt_rms_deg'], atol=1e-5)
        assert abs(tilt.max()-s['peak_tilt_deg']) < .0051
        fallen = (tilt>40) | (q[1:,2]<.14)
        assert not fallen[:-1].any() and fallen[-1]==(s['status']=='fall')
        assert np.all(np.diff(t['work'])>=0) and t['work'][-1]==s['work_j']
        assert s['ppo_ticks']==0 if mode.startswith('ik') else s['ppo_ticks']>0
        if s['status']=='returned':
            assert (t['phase'][-1]==2 and s['home_error_m']<=.35
                    and np.max(np.abs(t['cmd'][-4:]))==0)
        s['complete']=int(s['status']=='returned' and s['reachable_coverage']>=.99)
        s['wall_free_complete']=int(s['complete'] and not s['contact_ticks'])
        return s, curve


def aggregate(group):
    a=dict(mode=group[0]['mode'], n=len(group))
    for key in ('complete','wall_free_complete'):
        a[key] = sum(r[key] for r in group)
    for status in ('returned','fall','route_timeout','budget','no_safe_start','no_safe_return','stop_drift'):
        a[status]=sum(r['status']==status for r in group)
    assert (a['returned']+a['fall']+a['route_timeout']+a['budget']+
            a['no_safe_start']+a['no_safe_return']+a['stop_drift']) == len(group)
    for metric in ('reachable_coverage','all_free_coverage','coverage_at_300s',
                   'coverage_at_600s','coverage_at_900s','mean_coverage',
                   'first_95_s','first_99_s','elapsed_s','travel_m',
                   'tilt_rms_deg','peak_tilt_deg','work_j','work_j_per_m',
                   'rough_fraction','contact_ticks','boundary_f1','ppo_fraction'):
        values=[r[metric] for r in group]
        a[metric]=np.mean(values) if None not in values else None
        a[metric+'_sd']=np.std(values,ddof=1) if None not in values and len(group)>1 else None
    return a


def figure(out,stats,curves,seeds,budget,scale):
    w,h=1920,1120
    im=Image.new('RGB',(w,h),'#f4f7f7')
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,w,150),INK)
    text(d,58,54,f'Go2  /  不平整废墟上的自主探索与返航',43,'white',bold=True)
    text(d,60,111,f'同一楼层的 {len(seeds)} 个变体     ·     每次限时 {budget/60:g} 分钟     ·     40 × 30 m     ·     13 个房间     ·     {len(seeds)*len(stats)} 次物理仿真',25,'#c6dbe4')
    text(d,w-60,78,f'地面起伏上限   {7*scale:g} cm',35,'#89e4ca','rm',bold=True)
    text(d,60,214,'平均可达区覆盖率',31,INK,bold=True)
    text(d,1060,214,'任务终止时的结果',31,INK,bold=True)
    x0,x1,y0,y1=133,965,317,835
    x=lambda t:x0+t/budget*(x1-x0)
    y=lambda v:y1-v*(y1-y0)
    d.rectangle((x0,y0,x1,y1),'white')
    for a in np.linspace(0,1,6):
        d.line((x0,y(a),x1,y(a)),'#d5e0e5',2)
        text(d,x0-14,y(a),f'{a:.0%}',21,MUTE,'rm')
    for t in np.linspace(0,budget,6):
        d.line((x(t),y0,x(t),y1),'#d5e0e5',2)
        text(d,x(t),y1+30,f'{t/60:g}',22,MUTE,'mm')
    text(d,x1,913,'仿真时间（分钟）',22,MUTE,'rm')
    for mode in PLOT:
        label,color=STYLE[mode]
        d.line([(x(t),y(a)) for t,a in enumerate(curves[mode])],color,6,joint='curve')
    for xh,name,align in [(1065,'步态与规划','lm'),(1515,'覆盖率','rm'),(1640,'返航','rm'),(1746,'摔倒','rm'),(1850,'超时','rm')]:
        text(d,xh,286,name,23,MUTE,align)
    for i,r in enumerate(stats):
        mode=r['mode']
        label,color=STYLE[mode]
        yy=341+i*70
        bg='#e0f2eb' if mode=='risk' else 'white'
        d.rounded_rectangle((1058, yy-30, 1862, yy+30), 6,bg)
        if mode in PLOT:
            d.line((1074,yy,1108,yy),color,7)
        text(d,1120,yy,label,23,color if mode in PLOT else INK,limit=276)
        text(d,1515,yy,f'{r["reachable_coverage"]:.1%}',25,INK,'rm',bold=True)
        for col, val in [(1637,str(r['complete'])+'/'+str(r['n'])),(1740,r['fall']),
                         (1842,r['budget']+r['route_timeout'])]:
            text(d,col,yy,str(val),23,INK,'rm')
    d.line((58,973,w-58,973),'#ccdce0',2)
    text(d,60,1015,'返航成功要求可达区覆盖率 ≥ 99%，并在距起点 0.35 m 内停车。超时包括局部受困与达到总时限。失败后的地图保持最后观测。',23,INK)
    text(d,60,1070,'曲线对应表中带色线的六组。原 PPO 为直行权重，所有 PPO 组都有转向与脱困辅助。板缝检测为追加实验。采用仿真真值位姿。',22,MUTE)
    im.save(out/'benchmark.png')


def export_maps(root, seeds):
    """Store ROS-format occupancy and measured heights without hidden cells."""
    with ZipFile(root/'maps.zip', 'w', compression=ZIP_DEFLATED) as zipfile:
        for seed in seeds:
            for mode in MODES:
                folder = root/str(seed)/mode
                for name in ('map.pgm', 'map.yaml', 'metrics.json'):
                    zipfile.write(folder/name, f'{seed}/{mode}/{name}')
                with np.load(folder/'trace.npz', allow_pickle=False) as t:
                    buffer = io.BytesIO()
                    np.save(buffer, t['elevation'], allow_pickle=False)
                    zipfile.writestr(f'{seed}/{mode}/elevation.npy',buffer.getvalue())


def build(root,seeds):
    assert len(set(seeds))==len(seeds)
    data,stats,curves=[],[],{}
    for mode in MODES:
        group,lines=zip(*(audit(root,seed,mode) for seed in seeds))
        data.extend(group)
        stats.append(aggregate(group))
        curves[mode]=np.mean(lines,axis=0)
        print(mode,stats[-1]['complete'],round(stats[-1]['reachable_coverage'],4),flush=True)
    ((budget,scale),)={(s['budget_s'],s['scale']) for s in data}
    for seed in seeds:
        assert len({s['reachable_cells'] for s in data if s['seed']==seed})==1
    write_csv(root/'trials.csv',data)
    write_csv(root/'summary.csv',stats)
    write_csv(root/'curves.csv',[dict(second=t,**{m:r[t] for m,r in curves.items()})
                                 for t in range(budget+1)])
    figure(root,stats,curves,seeds,budget,scale)
    export_maps(root,seeds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(221,226)))
    args=p.parse_args()
    build(args.out,args.seeds)
