"""Render an offline context view of the collision scene, never fed to planning."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from . import world
from .movie import text, INK


def render(root,seed):
    m = world.build(seed,visual=True)
    d = mj.MjData(m)
    record = np.load(root/str(seed)/'gain'/'trace.npz')
    d.qpos[:] = record['q'][0]
    mj.mj_forward(m,d)
    opt=mj.MjvOption()
    opt.geomgroup[4]=1
    cam=mj.MjvCamera()
    cam.azimuth,cam.elevation,cam.distance=87,-67,49.8
    cam.lookat[:]=[20.,14.,0.]
    with mj.Renderer(m,720,1280,max_geom=3000) as renderer:
        renderer.update_scene(d,cam,scene_option=opt)
        scene=Image.fromarray(renderer.render())
    im=Image.new('RGB',(1280,858),INK)
    im.paste(scene,(0,80))
    draw=ImageDraw.Draw(im)
    text(draw,30,40,'Go2   /   震后楼层仿真场景',31,'white',bold=True)
    text(draw,1250,40,f'地图 {seed}     ·     40 × 30 m    /    13 个房间',23,'#a8e7d9','rm')
    text(draw,30,828,'俯视图仅供回放。机器人从左下方起步，规划只用已观测地图和位姿。',21,'#dbecf2')
    im.save(root/'scene.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('runs/benchmark'))
    parser.add_argument('--seed',type=int,default=101)
    args=parser.parse_args()
    render(args.out,args.seed)
