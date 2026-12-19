"""Run a continuous torque-driven ascent and survey. No replay or resets in the loop."""
import argparse
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from ..run import pose_of
from ..rough_run import _tilt
from .control import Walker
from .lidar import Survey
from .navigate import Pilot
from .scene import build, Surfaces, START, RISER, HARD_RISER, STEPS, RES

DT = .02
SCAN = 10


def contact_frame(m,d,walker,foot,steps,riser):
    """All collisions at 400 Hz, plus the horizontal support contacts at 50 Hz."""
    wall=lid=body=False
    for a,b in walker.contacts:
        if a<0 or b<0:
            continue
        if m.geom_bodyid[a]:
            a,b=b,a
        if m.geom_bodyid[a] or m.geom_bodyid[b]==0:
            continue
        wall |= bool(m.geom_group[a]==0)
        lid |= bool(m.geom_group[a]==1)
        body |= bool(m.geom_bodyid[b]==1)
    # Count contacts on the horizontal tread only. A foot touching a vertical
    # riser does not qualify. Rows are treads and columns are Go2 feet.
    support=np.zeros((STEPS,4),bool)
    for contact in d.contact:
        a,b=contact.geom
        if a in foot:
            a,b=b,a
        if a in steps and b in foot and abs(contact.frame[2])>.92:
            j=steps[a]
            if abs(contact.pos[2]-(j+1)*riser)<.01:
                support[j,foot[b]]=True
    return wall,lid,body,support


def simulate(out, mode='frontier', policy='fig3', riser=None, budget=140., seed=41,
             hard=False, ignore_traffic=False, traffic_delay=0., guarded=False):
    from .hazards import cart_at, Yield
    if riser is None:
        riser=HARD_RISER if hard else RISER
    if (ignore_traffic or traffic_delay) and not hard:
        raise ValueError('Moving obstacles exist only on the hard course')
    if guarded and (not hard or ignore_traffic or policy!='fig3'):
        raise ValueError('Guarded mode requires --hard with the Fig. 3 controller and traffic enabled')
    if not np.isfinite(traffic_delay):
        raise ValueError('Specify a finite traffic delay')
    if budget<=0 or not np.isfinite(budget):
        raise ValueError("Simulation budget must be positive and finite")
    begin=time.monotonic()
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    m=build(riser=riser,seed=seed,hard=hard)
    ss=Surfaces(m)
    d=mj.MjData(m)
    walker=Walker(m,d,ss.ground,ss.roof,*START,policy=policy,guarded=guarded)
    survey=Survey(m)
    nav=Pilot(mode)
    foot={g:j for j,g in enumerate(walker.ids)}
    steps={m.geom(f'tread_{i+1}').id:i for i in range(STEPS)}
    logs={key:[] for key in ('scan_ticks','height','wall','roof','coverage','q','ground','tilt','drop',
                             'support','cmd','wall_hit','roof_hit','body_hit','npoints')}
    arrival=None
    if hard:
        monitor=Yield(guarded)
        logs.update(mover=[],traffic=[],wait=[],cart_hit=[])
        cart=m.body('carrier').id
    stopping=None
    reason='budget'
    end=round(budget/DT)
    for k in range(end+1):
        t=k*DT
        pose=pose_of(d)
        xy=pose[:2]
        z=float(ss.ground(*xy))
        tilt=_tilt(d.qpos)
        wall,lid,body,support=contact_frame(m,d,walker,foot,steps,riser)
        if hard:
            hit=any(a>=0 and b>=0 and cart in (m.geom_bodyid[a],m.geom_bodyid[b])
                    and min(m.geom_bodyid[a],m.geom_bodyid[b])>0 for a,b in walker.contacts)
            d.mocap_pos[0]=cart_at(t-traffic_delay,riser)
            logs['mover'].append(d.mocap_pos[0].copy())
            logs['cart_hit'].append(bool(hit))
        logs['support'].append(support)
        logs['q'].append(d.qpos.copy())
        for key,val in [('wall_hit',wall),('roof_hit',lid),('body_hit',body),('ground',z),
                        ('tilt',tilt),('drop',walker.drop)]:
            logs[key].append(val)
        if hard and hit:
            reason='traffic_contact'
        elif tilt>np.deg2rad(40) or d.qpos[2]-z < .14 or not np.isfinite(d.qpos).all():
            reason='fall'
        elif lid or body or wall:
            reason='roof_contact' if lid else 'body_contact' if body else 'wall_contact'
        if arrival is None and xy[0]>=7.10 and abs(xy[1]-2.2)<.7 and z>=STEPS*riser-.01:
            arrival=k
        if stopping is not None and k-stopping>=30 and reason=='budget':
            reason=nav.done
            if reason=='returned' and np.linalg.norm(xy-START[:2])>.40:
                reason='return_drift'
        done=reason!='budget' or k==end
        if k%SCAN==0 or done:
            if reason!='fall':
                if hard:
                    mj.mj_fwdPosition(m,d)
                survey.scan(d)
            if hard:
                logs['traffic'].append(survey.traffic.copy())
                monitor.update(t,pose,survey.traffic)
            logs['scan_ticks'].append(k)
            logs['npoints'].append(survey.npoints)
            for layer in ('height','wall','roof'):
                logs[layer].append(getattr(survey,layer).copy())
            # Ground truth is used for evaluation only, never for planning.
            logs['coverage'].append(np.isfinite(survey.height[ss.walkable]).mean())
        waiting=hard and not ignore_traffic and monitor.active(t)
        if hard:
            logs['wait'].append(bool(waiting and not done))
        if done:
            break
        # A stopped vehicle is a temporary route obstruction. Its latest
        # measured footprint never becomes a permanent wall in the map.
        obstacles=survey.wall
        if hard and not ignore_traffic and t-monitor.last_motion>=.6:
            obstacles=survey.wall | survey.traffic
        v,w=nav.command(t,pose,survey.height,obstacles) if stopping is None and not waiting else (0.,0.)
        if guarded and t<monitor.slow_until:
            v=min(v,.24)
        if nav.done and stopping is None:
            stopping=k
        logs['cmd'].append((v,w))
        walker.step(v,w)
    log={name:np.asarray(values) for name,values in logs.items()}
    q=log['q']
    observed=np.isfinite(survey.height)&ss.walkable
    err=np.abs(survey.height[observed]-ss.reference[observed])
    support=log['support'][:arrival+1 if arrival is not None else None]
    touched=support.any(axis=0)
    first=[round(float(np.flatnonzero(col.any(axis=1))[0])*DT,2) if col.any() else None
           for col in support.transpose(1,0,2)]
    climbed=(arrival is not None and all(v is not None for v in first) and first==sorted(first)
             and not any(log[name][:arrival+1].any() for name in ('wall_hit','roof_hit','body_hit'))
             and max(logs['tilt'][:arrival+1])<=np.deg2rad(40))
    stats=dict(mode=mode,policy=policy,seed=seed,riser_m=riser,steps=STEPS,
               result=reason,elapsed_s=round(k*DT,2),scans=survey.scans,points=logs['npoints'][-1],
               observed_cells=int(observed.sum()),surface_cells=int(ss.walkable.sum()),
               coverage=round(float(log['coverage'][-1]),6),initial_coverage=round(float(log['coverage'][0]),6),
               height_mae_m=round(float(err.mean()),6),height_p99_m=round(float(np.quantile(err,.99)),6),
               distance_m=round(float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()),3),
               final_xy=q[-1,:2].round(4).tolist(),home_error_m=round(float(np.linalg.norm(q[-1,:2]-START[:2])),3),
               feet_per_step=touched.sum(axis=1).tolist(),first_support_s=first,ascent_verified=bool(climbed),
               landing_s=None if arrival is None else round(arrival*DT,2),
               ascent_m=None if arrival is None else round(logs['ground'][arrival]-logs['ground'][0],4),
               max_tilt_deg=round(float(np.degrees(log['tilt'].max())),2),
               wall_ticks=sum(logs['wall_hit']),roof_ticks=sum(logs['roof_hit']),body_ticks=sum(logs['body_hit']),
               under_low_s=round(float(np.sum(ss.roof(q[:,0],q[:,1])-log['ground']<.38))*DT,2),
               ppo_drop_m=round(float(log['drop'].max()),4),goals=len(nav.goals))
    if hard:
        log['hard']=np.array(True)
        stats.update(hard=True,ignore_traffic=ignore_traffic,traffic_delay=traffic_delay,guarded=guarded,
                     wait_s=round(float(log['wait'].sum())*DT,2),
                     traffic_ticks=int(log['cart_hit'].sum()),
                     traffic_scans=int(log['traffic'].any(axis=(1,2)).sum()),
                     closest_cart_m=round(float(np.linalg.norm(q[:,:2]-log['mover'][:,:2],axis=1).min()),3))
    print(json.dumps(stats,ensure_ascii=False),flush=True)
    survey.save(out)
    np.savez_compressed(out/'trace.npz',**log,riser=riser,dt=DT,seed=seed,goals=np.asarray(nav.goals))
    np.savez_compressed(out/'map.npz',height=survey.height,wall=survey.wall,roof=survey.roof,resolution=RES)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(f'Total runtime {time.monotonic()-begin:.2f}s',flush=True)
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('patrol','frontier','nearest'),default='frontier')
    p.add_argument('--policy',choices=('fig3','original','rule'),default='fig3')
    p.add_argument('--seed',type=int,default=41)
    p.add_argument('--budget',type=float,default=140.)
    p.add_argument('--riser',type=float)
    p.add_argument('--hard',action='store_true')
    p.add_argument('--guarded',action='store_true',help='Add early braking and a clearance-based crouch floor')
    p.add_argument('--ignore-traffic',action='store_true',help='Ablation: do not yield to the moving cart')
    p.add_argument('--traffic-delay',type=float,default=0.,help='Shift the carrier crossing time in seconds')
    simulate(**vars(p.parse_args()))
