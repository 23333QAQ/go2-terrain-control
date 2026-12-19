"""Convert WFC geometry to MuJoCo, sample local height and headroom, and audit both."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from exploration.world import model_root

SIDE = 2000


def vec(*a):
    return ' '.join(f'{v:.10g}' for v in a)


def footprint(surface, row, upper):
    """Intersect vertical lines with oriented boxes in their local frames."""
    centre, half = row[:3], row[3:6]
    if len(row) == 10:
        mat = np.empty(9)
        mj.mju_quat2Mat(mat,row[6:])
        mat = mat.reshape(3,3)
    else:
        mat = np.eye(3)
    bound = np.abs(mat)@half
    i,j = np.maximum(0, np.floor((centre-bound)[:2]*50).astype(int))
    k,l = np.minimum(SIDE, np.ceil((centre+bound)[:2]*50).astype(int))
    x=(np.arange(i,k)+.5)*.02-centre[0]
    y=(np.arange(j,l)[:,None]+.5)*.02-centre[1]
    low, high = -np.inf,np.inf
    for a in range(3):
        delta=mat[0,a]*x+mat[1,a]*y
        if abs(mat[2,a])<1e-10:
            high = np.where(np.abs(delta)<=half[a]+1e-10,high,-np.inf)
        else:
            mid=-delta/mat[2,a]
            r=half[a]/abs(mat[2,a])
            low, high=np.maximum(low,mid-r),np.minimum(high,mid+r)
    target=surface[j:l,i:k]
    if upper:
        np.maximum(target, centre[2]+np.where(high>=low,high,-np.inf),out=target)
    else:
        np.minimum(target, centre[2]+np.where(high>=low,low,np.inf),out=target)


def build(folder, out, scene, visual=False):
    out.mkdir(parents=True,exist_ok=True)
    root = model_root(visual)
    body, asset = root.find('worldbody'), root.find('asset')
    body.find("geom[@name='floor']").attrib.update(group='5',size='20 20 .1',pos='20 20 .1')
    if visual:
        root.find('statistic').set('center','20 20 1')
        root.find('visual/map').set('znear','.0005')
    else:
        root.find('compiler').attrib.pop('meshdir',None)
    ground = np.full((SIDE,SIDE),.1,np.float32)
    roof = np.full_like(ground,100.)
    with np.load(folder/'solids.npz',allow_pickle=False) as parts:
        for name in ('boxes','roofs'):
            base = name=='boxes'
            for index, row in enumerate(parts[name]):
                geom = ET.SubElement(body,'geom',name=f'{name}_{index}',type='box',
                                     size=vec(*row[3:6]),pos=vec(*row[:3]),group='5' if base else '1',
                                     rgba='.88 .86 .83 1' if base else '.71 .74 .82 1')
                if not base:
                    geom.set('quat',vec(*row[6:]))
                footprint(ground if base else roof,row,base)
        hdir = out/f'h{scene}'
        hdir.mkdir(exist_ok=True)
        for k, (p, heights) in enumerate(zip(parts['origins'], parts['fields'], strict=True)):
            lo,hi=float(heights.min()),float(heights.max())
            if not np.isfinite([lo,hi]).all():
                raise ValueError('Non-finite terrain')
            # MuJoCo normalizes binary fields to [0,1]. Retain both range and offset.
            file = hdir/f'{k}.bin'
            file.write_bytes(np.array(heights.shape,dtype='<i4').tobytes()+heights.astype('<f4').tobytes())
            # MuJoCo also applies the visual robot's meshdir to relative hfields.
            filename = file.resolve() if visual else file.relative_to(out)
            ET.SubElement(asset,'hfield',name=f'h{k}',file=filename.as_posix(),
                          size=vec(1,1,max(hi-lo,1e-6),max(lo,.02)))
            ET.SubElement(body,'geom',name=f'hf_{k}',type='hfield',hfield=f'h{k}',group='5',
                          pos=vec(*p,lo),rgba='.84 .82 .80 1')
            u,v=np.rint((p-1)*50).astype(int)
            target=ground[v:v+100,u:u+100]
            np.maximum(target,(heights[:-1,:-1]+heights[1:,1:])*.5,out=target)
    path=out/f'{scene}.xml'
    ET.ElementTree(root).write(path,encoding='unicode')
    m=mj.MjModel.from_xml_path(str(path))
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    # Check world coordinates and axis conventions against the compiled collision shapes.
    for high,grid,g in [(True,ground,5),(False,roof,1)]:
        group=np.zeros(6,np.uint8)
        group[g]=1
        direction=np.array([0.,0.,-1. if high else 1.])
        errors=[]
        for i,j in np.random.default_rng(scene+14).integers(0,SIDE,(512,2)):
            pos=np.array([.02*(j+.5),.02*(i+.5),6. if high else -2.])
            hit=mj.mj_ray(m,d,pos,direction,group,True,-1,None,None)
            z=100. if hit<0 else pos[2]+direction[2]*hit
            errors.append(abs(z-float(grid[i,j])))
        print('scene',scene,'layer',g,'p99/max m',np.quantile(errors,[.99,1.]),flush=True)
        if np.quantile(errors,.99)>.003:
            raise ValueError('Collision and height sensor disagree')
    with (out/f'{scene}.bin').open('wb') as f:
        ground.tofile(f)
        roof.tofile(f)
    return ground,roof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--ids',nargs='+',type=int,default=list(range(10)))
    args=parser.parse_args()
    for idx in args.ids:
        build(args.root/'scenes'/str(idx),args.root/'data',idx)
