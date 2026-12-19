"""Isolate height selection on paired, six-metre, torque-driven Go2 routes.

The 6 m goal and 30 s deadline follow Miki et al. (ICRA 2024, IV-A).
This is a new MuJoCo evaluation for this repository's Go2 controllers.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..world import model_root
from ..rough_run import _tilt
from ..run import pose_of
from .climb import OFFSETS
from .control import Walker
from .navigate import ascend
from .run import DT, contact_frame
from .scene import START, STEPS, TREAD, Surfaces, vec

METHODS = ('high', 'low', 'rule', 'learned', 'guarded', 'legacy')
RISE_CM = (0., 7.5, 9., 10.)
GAP_CM = (0., 37., 35.4, 34.)  # Zero denotes an open roof.
EDGE = 2.50
BEAM = (5.80, 6.60)
LENGTH = 6.
TIMEOUT = 30.


def lane(riser, gap, visual=False):
    root = model_root(visual)
    if not visual:
        root.find('compiler').attrib.pop('meshdir', None)
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('group','5')

    def box(name, a, b, bottom, top, group):
        color = '.84 .48 .23 1' if group == 1 else '.68 .74 .80 1'
        ET.SubElement(world,'geom',name=name,type='box',group=str(group),
                      pos=vec((a+b)/2,START[1],(bottom+top)/2),
                      size=vec((b-a)/2,1.2,(top-bottom)/2),rgba=color)

    top = STEPS*riser
    if riser:
        for k in range(STEPS):
            x = EDGE+k*TREAD
            box(f'tread_{k+1}',x,x+TREAD,0.,(k+1)*riser,5)
        box('landing',EDGE+STEPS*TREAD,9.,0.,top,5)
    if gap:
        box('beam',*BEAM,top+gap,top+gap+.15,1)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class HeightOverride:
    """Use the same 12 residual outputs, replacing only the crouch command."""
    def __init__(self, actor, method):
        self.actor, self.method = actor, method

    def __call__(self, obs):
        action = self.actor(obs).copy()
        if self.method == 'high':
            action[12] = 0.
        elif self.method == 'low':
            action[12] = .75  # 0.75 * 8 cm. Same rate limiter as the learned action.
        elif self.method == 'rule':
            action[12] = obs[80:105].max()
        else:
            raise ValueError(self.method)
        return action


def trial(m, surface, riser_cm, clearance_cm, method, i, trace=None):
    """Return one row, optionally recording qpos for offline inspection."""
    if method not in METHODS:
        raise ValueError(method)
    start = tuple(a+b for a,b in zip(START,OFFSETS[i]))
    d = mj.MjData(m)
    w = Walker(m,d,surface.ground,surface.roof,*start,
               policy='rule' if method=='legacy' else 'fig3',guarded=method=='guarded')
    if method in ('high','low','rule'):
        w.actor = HeightOverride(w.actor,method)
    feet = {g:j for j,g in enumerate(w.ids)}
    steps = {m.geom(f'tread_{j+1}').id:j for j in range(STEPS)} if riser_cm else {}
    first = np.full(STEPS,-1)
    peak = drop = 0.
    inside = False
    end = round(TIMEOUT/DT)
    for k in range(end+1):
        pose = pose_of(d)
        x,y = pose[:2]
        z = float(surface.ground(x,y))
        tilt = _tilt(d.qpos)
        peak,drop = max(tilt,peak),max(drop,w.drop)
        wall,lid,body,support = contact_frame(m,d,w,feet,steps,riser_cm/100)
        first[(first<0) & support.any(axis=1)] = k
        inside |= bool(clearance_cm and BEAM[0] <= x <= BEAM[1] and abs(y-START[1]) < .7)
        if trace is not None:
            trace.append(d.qpos.copy())
        if lid:
            result='roof_contact'
        elif body or wall:
            result='body_contact'
        elif not np.isfinite(d.qpos).all() or tilt>np.deg2rad(40) or d.qpos[2]-z<.14:
            result='fall'
        elif abs(y-START[1])>.70 or x<.4:
            result='off_path'
        elif x-start[0]>=LENGTH:
            if riser_cm and (np.any(first<0) or np.any(np.diff(first)<=0) or
                             z<STEPS*riser_cm/100-.01):
                result='missing_support'
            elif clearance_cm and not inside:
                result='skipped_beam'
            else:
                result='success'
        elif k==end:
            result='timeout'
        else:
            w.step(*ascend(pose))
            continue
        break
    course = ('mixed' if clearance_cm else 'stairs') if riser_cm else ('beam' if clearance_cm else 'flat')
    return dict(method=method, course=course, riser_cm=riser_cm, clearance_cm=clearance_cm,
                start_id=i,success=int(result=='success'),result=result,time_s=round(k*DT,2),
                progress_m=round(float(x-start[0]),4),tilt_deg=round(float(np.degrees(peak)),2),
                steps=int((first>=0).sum()),drop_cm=round(drop*100,3),
                entered_beam=int(inside),start_x=start[0],start_y=start[1],yaw=start[2])


def batch(item):
    rise,gap,method=item
    m=lane(rise/100,gap/100)
    s=Surfaces(m)
    return [trial(m,s,rise,gap,method,i) for i in range(len(OFFSETS))]


def summarize(rows):
    stats={}
    for course in ('flat','stairs','beam','mixed'):
        stats[course]={}
        for method in METHODS:
            group=[r for r in rows if r['course']==course and r['method']==method]
            counts={res:sum(r['result']==res for r in group)
                    for res in sorted({r['result'] for r in group})}
            stats[course][method]=dict(n=len(group),**counts)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.workers<1:
        p.error('Use a positive worker count')
    args.out.mkdir(parents=True,exist_ok=True)
    tasks=[(r,c,m) for r in RISE_CM for c in GAP_CM for m in METHODS]
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(batch,tasks):
            rows.extend(group)
            print(len(rows),group[0]['course'],group[0]['method'],flush=True)
    with (args.out/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    stats=summarize(rows)
    (args.out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    main()
