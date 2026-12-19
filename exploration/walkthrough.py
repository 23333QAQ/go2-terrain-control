"""Replay the opening seconds of a real trial with a close camera and live map."""
import argparse
import math
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from . import world
from .mapping import ANGLES, RES
from .walk import Walker
from .movie import text, dog, diamond, INK, MUTE, TEAL


def replay(seed, record, seconds):
    """Re-execute logged commands; reject nonmatching dynamics before rendering."""
    model = world.build(seed)
    data = mj.MjData(model)
    robot = Walker(model, data, *world.START)
    states = []
    for tick in range(seconds * 50):
        i = tick // 10
        if tick % 10 == 0:
            np.testing.assert_allclose(data.qpos, record['q'][i], atol=1e-8, rtol=0,
                                       err_msg='Render on the original simulation platform')
        if tick % 2 == 0:
            states.append(data.qpos.copy())
        robot.step(*record['cmd'][i])
    return np.array(states)


def render(root, seed):
    with np.load(root / str(seed) / 'gain' / 'trace.npz') as data:
        record = dict(data)
    states = replay(seed, record, min(20, int(record['time'][-1])))
    model = world.build(seed, visual=True)
    data = mj.MjData(model)
    option = mj.MjvOption()
    option.geomgroup[4] = 1
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 100, -41, 2.1
    temp = root/'walkthrough.tmp.mp4'
    proc = subprocess.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','1440x810','-r','25','-i','-','-an','-vcodec','libx264','-threads','3',
          '-pix_fmt','yuv420p','-preset','veryfast','-crf','17','-movflags','+faststart',str(temp)],
          stdin=subprocess.PIPE)
    grid = np.zeros_like(record['grid'])
    with mj.Renderer(model, 542, 818, max_geom=3000) as renderer:
        for f,q in enumerate(states):
            t, i = f/25, f//5
            data.qpos[:] = q
            mj.mj_forward(model, data)
            cam.lookat[:] = [q[0]+.13,q[1],.17]
            # Raise the view at a doorway to avoid occlusion by a side wall.
            cam.elevation = -41-37*math.exp(-((q[0]-7.55)/.95)**2)
            renderer.update_scene(data, cam, scene_option=option)
            im = Image.new('RGB', (1440,810), '#f3f7f8')
            d = ImageDraw.Draw(im)
            d.rectangle((0,0,1440,94), INK)
            text(d,31,47,'Go2',38,'#7be5bf',bold=True)
            text(d,126,47,'从第一束扫描到穿过门洞',34,'white',bold=True)
            text(d,1409,47,f'地图 {seed}   /   原速回放    {t:05.2f} s',24,'#d6eaee','rm')
            text(d,32,135,'关节力矩控制   /   MuJoCo',25,INK)
            text(d,868,135,'局部占据栅格   /   10 cm',25,INK)
            im.paste(Image.fromarray(renderer.render()), (32,169))
            if f%5 == 0:
                a,b = record['offsets'][i:i+2]
                grid.ravel()[record['cells'][a:b]] = record['values'][a:b]
                # The dog starts near the southwest corner of the floor.
                image = np.array([[44,67,86],[226,238,239],[4,19,27]], np.uint8)[grid[:140,:140][::-1]]
                tile = Image.fromarray(image).resize((542,542),Image.Resampling.NEAREST)
                overlay = ImageDraw.Draw(tile,'RGBA')
                scale = 542/(140*RES)
                def xy(p):
                    return (p[0]*scale, 542-p[1]*scale)
                x,y = xy(record['pose'][i])
                yaw = record['pose'][i,2]
                for a, r in zip(ANGLES[::6]+yaw,record['ranges'][i,::6]*scale):
                    overlay.line((x,y,x+math.cos(a)*r,y-math.sin(a)*r),(0,149,126,110),1)
                overlay.line([xy(p) for p in record['pose'][:i+1]], TEAL,5)
                diamond(overlay,*xy(record['goal'][i]),10)
                dog(overlay,x,y,yaw)
            im.paste(tile,(868,169))
            text(d,32,747,'速度指令',19,MUTE)
            text(d,32,781,f"{record['cmd'][i,0]:.2f} m/s",23,TEAL)
            text(d,250,747,'转向指令',19,MUTE)
            text(d,250,781,f"{record['cmd'][i,1]:+.2f} rad/s",23,TEAL)
            text(d,512,747,'全楼层可达区覆盖率',19,MUTE)
            text(d,512,781,f"{record['coverage'][i]:.2%}",23,TEAL)
            text(d,868,747,'青线为激光采样，菱形为探索目标',20,INK)
            text(d,868,781,'仿真位姿  ·  360° 扫描  ·  5.5 m 量程',20,MUTE)
            if f in (0,150,350):
                im.save(root/f'walk-{f}.png')
            proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('ffmpeg failed')
    temp.replace(root/'walkthrough.mp4')
    print('verified and rendered',len(states),'frames')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/benchmark'))
    parser.add_argument('--seed', type=int, default=101)
    args=parser.parse_args()
    render(args.out,args.seed)
