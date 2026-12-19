"""Generate reproducible local crossing tasks without using controller outcomes."""
import argparse
from pathlib import Path
import numpy as np


def sample(folder, scene, count):
    rng = np.random.default_rng(80970 + scene)
    floor, top = np.fromfile(folder / f'{scene}.bin','<f4').reshape(2,2000,2000)
    pools = [[],[],[]]
    used = set()
    for _ in range(160):
        n = 12000
        x,y = rng.uniform(.7,39.3,(2,n))
        yaw = rng.integers(16,size=n)*(np.pi/8)
        length = rng.uniform(2.6,3.2,n)
        c,s = np.cos(yaw),np.sin(yaw)
        ex,ey = x+length*c,y+length*s
        keep = (ex>.7)&(ex<39.3)&(ey>.7)&(ey<39.3)
        def probe(forward, lateral):
            u,v = forward[None,:,None], np.array(lateral)[None,None,:]
            xx, yy, a, b = [v[:,None,None] for v in (x,y,c,s)]
            i,j = ((yy+u*b+v*a)*50).astype(int), ((xx+u*a-v*b)*50).astype(int)
            # Vectorized probes beyond the requested endpoint are masked below.
            i,j=i.clip(0,1999),j.clip(0,1999)
            return floor[i,j], top[i,j]-floor[i,j]
        x,y,yaw,c,s,length = [v[keep] for v in (x,y,yaw,c,s,length)]
        pad, gap = probe(np.linspace(-.32,.42,8),[-.21,0.,.21])
        safe = (np.ptp(pad, axis=(1,2))<.035)&(gap.min((1,2))>.43)
        x,y,yaw,c,s,length = [v[safe] for v in (x,y,yaw,c,s,length)]
        if not len(x):
            continue
        along=np.arange(0.,3.55,.05)
        z,h = probe(along,[-.2,-.10,0.,.1,.2])
        inside=along[None,:] <= length[:,None]+.30
        for a in (z,h):
            a[~inside]=np.nan
        step=np.nanmax(np.abs(np.diff(z,axis=1)),(1,2))
        span=np.nanmax(z,(1,2))-np.nanmin(z,(1,2))
        slope=np.nanmax(np.ptp(z,axis=2),axis=1)
        clearance=np.nanmin(h,(1,2))
        visible=np.sum(h[:,:,2]<.38,axis=1)
        for k in range(len(x)):
            if clearance[k]<.305 or step[k]>.215 or slope[k]>.22:
                continue
            if step[k]<=.08 and slope[k]<=.10 and span[k]<=.30 and clearance[k]>.42:
                level=0
            elif step[k]<=.105 and slope[k]<=.125 and span[k]<=.4 and visible[k]>=5:
                level=1
            elif (.11<=step[k] or span[k]>.4) and slope[k]<=.205:
                level=2
            else:
                continue
            if len(pools[level])>=count:
                continue
            key = (int(x[k]*3),int(y[k]*3),round(yaw[k]*2))
            if key in used:
                continue
            used.add(key)
            pools[level].append([x[k],y[k],yaw[k],length[k],level,
                                 step[k],span[k],clearance[k],z[k,0,2],z[k,int(length[k]/.05),2]])
        if min(map(len,pools))>=count:
            break
    print('scene',scene,'available',list(map(len,pools)),flush=True)
    if min(map(len,pools))<32:
        raise ValueError(f'Not enough routes in scene {scene}')
    n=min(map(len,pools))
    rows=np.array([v[:n] for v in pools]).transpose(1,0,2).reshape(-1,10)
    np.savetxt(folder/f'{scene}.txt',rows[:,:5],fmt='%.9f %.9f %.9f %.9f %d')
    np.savetxt(folder/f'{scene}_profile.csv',rows,fmt='%.6f',delimiter=',',comments='',
               header='x,y,yaw,distance,level,step,span,clearance,start_z,end_z')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--ids',nargs='+',type=int,default=list(range(10)))
    a=p.parse_args()
    for idx in a.ids:
        sample(a.data,idx,128 if idx<8 else 32)
