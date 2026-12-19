"""Reproduce the paired Go2 side views directly from the 50 Hz MuJoCo trials.

From the repo root:
    python -m exploration.terrace.motion_movie --root runs/yaoqi/terrace/motion_baselines
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from exploration.confined_render import camera, illuminate, studio
from exploration.movie import text
from exploration.rough_movie import smooth
from exploration.terrace.motion_baselines import (
    BEAM, DT, EDGE, LENGTH, STEPS, TREAD, Surfaces, lane, trial,
)


CASE, RISE, CLEARANCE = 0, 9., 35.4
TOP = STEPS*RISE/100.
UNDER = TOP + CLEARANCE/100.
FPS = 25
W, H = 1920, 1080
PANEL = (908, 390)
PAPER, FG, DIM = '#0b1c2b', '#f8fbff', '#bfd3dc'
MINT, RED = '#73e4c9', '#ff977e'
METHODS = {
    'high': ('正常站高', '#c6d6ec'),
    'low': ('固定下蹲 6 cm', '#c6d6ec'),
    'learned': ('微调 PPO', MINT),
    'legacy': ('原策略 + 规则下蹲', '#9fc4fc'),
}
RESULT = {'roof_contact': '触梁终止', 'body_contact': '机身触阶终止', 'success': '到达终点'}
# The featured comparison is a real animation frame, not a montage of different times.
FEATURED = 566


def simulate(root):
    with (root/'trials.csv').open(newline='') as f:
        rows = [row for row in csv.DictReader(f) if row['course']=='mixed'
                and float(row['riser_cm'])==RISE and float(row['clearance_cm'])==CLEARANCE
                and int(row['start_id'])==CASE and row['method'] in METHODS]
    if len(rows)!=len(METHODS) or {r['method'] for r in rows}!=set(METHODS):
        raise ValueError('Missing or duplicate comparison cases')
    m = lane(RISE/100, CLEARANCE/100)
    surface = Surfaces(m)
    runs = {}
    for key in METHODS:
        ref = next(r for r in rows if r['method']==key)
        trace = []
        row = trial(m, surface, RISE, CLEARANCE, key, CASE, trace=trace)
        for field, actual in row.items():
            if str(actual)!=ref[field]:
                raise ValueError(f'{key}/{field} changed: {actual} vs {ref[field]}')
        q = np.asarray(trace)
        assert q.shape==(1+round(row['time_s']/DT),19) and np.isfinite(q).all()
        focus = np.column_stack([smooth(col, 12) for col in q[:,:3].T])
        runs[key] = (q, row, focus)
        print(key, row['result'], row['time_s'], flush=True)
    for q, _, _ in runs.values():
        np.testing.assert_allclose(q[0], runs['high'][0][0], atol=1.e-12, rtol=0)
    return runs


def display_model(width, height, quality=3072):
    # Apply visual-only materials to a second compile. This model never advances time.
    m = lane(RISE/100, CLEARANCE/100, visual=True)
    studio(m)
    m.material('slab').rgba[:3] = [.797,.79,.76]
    m.material('gray').rgba[:3] = [.055,.58,.62]
    m.material('metal').rgba[:3] = [.68,.71,.74]
    m.geom_rgba[m.geom_group==5,:3] = [.80,.79,.77]
    m.vis.headlight.ambient[:] = [.51,.56,.64]
    m.vis.headlight.diffuse[:] = [.14,.15,.17]
    m.vis.headlight.specular[:] = [.18,.18,.18]
    m.vis.quality.shadowsize = quality
    m.vis.quality.offsamples = 4
    m.vis.map.shadowclip = 2.95/m.stat.extent
    m.vis.map.znear = .025/m.stat.extent
    m.vis.map.fogstart, m.vis.map.fogend = 3.9/m.stat.extent, 9./m.stat.extent
    m.vis.rgba.fog[:] = [.81,.88,.94,1.]
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1,1,1,0,1,1]
    return m, mj.MjData(m), opt


def filming(focus, photo=False):
    # As the landing approaches, bring the eye to the height of the underside.
    # This removes foreshortening of the critical headroom across all four runs.
    x, y, z = focus
    t = np.clip((x-4.10)/1.20, 0., 1.)
    t = t*t*(3-2*t)
    def mix(a,b):
        return float(a+(b-a)*t)
    dist = mix(1.74, 3.75 if photo else 3.10)
    span = mix(.797 if photo else .765, .728 if photo else .70)
    yaw = mix(69. if photo else 74., 81.)
    eye_height = mix(z-.074, TOP+.229)
    pitch = mix(-9. if photo else -7., -np.degrees(np.arcsin((UNDER-eye_height)/dist)))
    return (camera((x+(.047 if photo else .078), y, eye_height), yaw, pitch, dist),
            np.degrees(2*np.arctan(span/(2*dist))), t)


def render(renderer, model, q, focus, photo=False):
    m,d,opt = model
    d.qpos[:] = q
    mj.mj_forward(m,d)
    cam,fov,t = filming(focus,photo)
    m.vis.global_.fovy = fov
    renderer.update_scene(d,cam,scene_option=opt)
    fill = renderer.scene.lights[0]
    fill.ambient[:] = np.array([.46,.5,.59]) + t*np.array([.12,.13,.14])
    sun = np.array([.75,.67,.54]) - t*np.array([.10,.10,.10])
    if photo:
        # Sample a broad key and a weaker fill above the same, unmodified qpos.
        # The two light contributions use independent shadow maps.
        rgb = None
        for j in range(32):
            phase = 2.399963*j
            rho = .14*np.sqrt((j+.5)/32)
            direction = [-.42+rho*np.cos(phase), .62+rho*np.sin(phase), -1.]
            if j%4==3:
                direction = [-.38+rho*np.cos(phase), 1.58+rho*np.sin(phase), -.4]
            illuminate(renderer,cam,4.0,direction,sun)
            pixels = renderer.render()
            if rgb is None:
                rgb = np.zeros_like(pixels,dtype=np.float32)
            rgb += pixels
        rgb = np.clip(rgb/32.+.5,0,255).astype('u1')
    else:
        illuminate(renderer,cam,4.,[-.42,.66,-1.],sun)
        rgb = renderer.render()
    # Background only. No added surface beneath or above the robot.
    sky = (rgb==0).all(axis=2)
    row = np.linspace(0.,1.,rgb.shape[0])[:,None,None]
    bg = (np.array([177,205,230])+row*np.array([40,28,14])).astype('u1')
    np.copyto(rgb,bg,where=sky[:,:,None])
    return Image.fromarray(rgb)


def phase(x):
    if x < EDGE-.28:
        return '接近楼梯'
    if x < EDGE+STEPS*TREAD+.17:
        return '攀登台阶'
    if x < BEAM[0]-.29:
        return '接近低梁'
    if x <= BEAM[1]+.30:
        return '穿行梁下'
    return '驶向终点'


def backdrop():
    im = Image.new('RGB',(W,H),PAPER)
    dr = ImageDraw.Draw(im)
    text(dr,40,47,'Go2',38,MINT,bold=True)
    dr.line((154,29,154,66),'#55717f',2)
    text(dr,182,47,'楼梯与低梁通行对照',33,FG,bold=True)
    text(dr,570,49,f'{STEPS} 级台阶，每级 {RISE:g} cm     /     梁下净高 {CLEARANCE:g} cm     /     目标 {LENGTH:g} m',22,DIM)
    text(dr,1530,49,'仿真时间',21,DIM)
    dr.line((40,91,W-40,91),'#344e63',2)
    for j, (name,color) in enumerate(METHODS.values()):
        x, y = 40+932*(j%2), 126+464*(j//2)
        dr.rectangle((x,y-13,x+6,y+13),color)
        text(dr,x+20,y,name,26,FG,bold=True)
    text(dr,40,1048,f'MuJoCo 仿真     /     起点编号 {CASE:02}     /     同一起点，同步原速回放',20,DIM)
    text(dr,1880,1048,'色条表示前进距离，终止后保留最后一帧。',20,DIM,'rm')
    return im


def panel(im, tile, j, idx, q, row):
    x,y = 40+932*(j%2),126+464*(j//2)
    im.paste(tile,(x,y+28))
    dr = ImageDraw.Draw(im)
    done = idx == len(q)-1
    pos = q[idx,0]
    advance = pos-row['start_x']
    color = FG if not done else MINT if row['success'] else RED
    label = phase(pos) if not done else RESULT[row['result']]+f"   {row['time_s']:.2f} s 定格"
    text(dr,x+PANEL[0],y,label,23,color,'rm',done)
    text(dr,x+533 if done else x+717,y,f'{advance:.2f} m',20,DIM,'rm')
    ybar = y+28+PANEL[1]
    dr.rectangle((x,ybar,x+PANEL[0]-1,ybar+4),'#2e495e')
    bar = int(np.clip(advance/LENGTH,0,1)*PANEL[0])
    if bar:
        barcolor = color if done else METHODS[row['method']][1]
        dr.rectangle((x,ybar,x+bar-1,ybar+4),barcolor)


def make_movie(runs, out, stills=False):
    model=display_model(*PANEL)
    bg=backdrop()
    last=max(len(q)-1 for q,_,_ in runs.values())
    step=round(1/DT/FPS)
    assert np.isclose(step*DT*FPS,1.)
    ticks=list(range(0,last,step))+[last]
    hold=round(2.5*FPS)
    if stills:
        ticks=[FEATURED,last]
    path=out/'comparison.mp4'
    tmp=out/'comparison.tmp.mp4'
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','4',
         '-pix_fmt','yuv420p','-preset','veryfast','-crf','20','-movflags','+faststart',str(tmp)]
    frames={}
    with mj.Renderer(model[0],PANEL[1],PANEL[0],max_geom=500) as r:
        proc=None if stills else subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for k in ticks:
                im=bg.copy()
                text(ImageDraw.Draw(im),1880,47,f'{k*DT:.2f} s',34,FG,'rm',True)
                for j,(key,(q,row,focus)) in enumerate(runs.items()):
                    i=min(k,len(q)-1)
                    if key not in frames or frames[key][0]!=i:
                        frames[key]=(i,render(r,model,q[i],focus[i]))
                    panel(im,frames[key][1],j,i,q,row)
                if k==FEATURED:
                    im.save(out/'comparison.png')
                elif k==last:
                    im.save(out/'finish.png')
                if proc:
                    pixels=im.tobytes()
                    for _ in range(hold if k==last else 1):
                        proc.stdin.write(pixels)
        finally:
            if proc:
                proc.stdin.close()
                proc.wait()
    if proc:
        if proc.returncode:
            raise RuntimeError('ffmpeg encoding failed')
        tmp.replace(path)
        print(path,flush=True)


def photos(runs,out):
    width,height=2560,1440
    model=display_model(width,height,4096)
    q=runs['learned'][0]
    with mj.Renderer(model[0],height,width,max_geom=500) as r:
        for name,tick in [('stairs',279),('beam',537)]:
            im=render(r,model,q[tick],q[tick,:3],photo=True)
            im.save(out/f'{name}.png')
            print(name,tick,tick*DT,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='Folder with a local trials.csv; writes media/ beneath it')
    parser.add_argument('--stills',action='store_true')
    args=parser.parse_args()
    runs=simulate(args.root)
    out=args.root/'media'
    out.mkdir(exist_ok=True)
    stats=dict(source='../trials.csv', case_id=CASE, fps=FPS, dt=DT,
               trial_rows=[row for _,row,_ in runs.values()],
               comparison_tick=FEATURED, stills={'method':'learned','stairs_tick':279,'beam_tick':537})
    (out/'replay.json').write_text(json.dumps(stats,indent=2)+'\n')
    photos(runs,out)
    make_movie(runs,out,args.stills)


if __name__=='__main__':
    main()
