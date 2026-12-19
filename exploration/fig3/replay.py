"""Go2 trial replay. Render original trajectory samples in the held-out physics scene."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from ..world import model_root

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..confined_render import camera, illuminate, renderer, studio
from ..movie import text
from ..rough_movie import smooth
from .physics import build


def model(scene, out, number, q):
    """Cull distant tiles before loading the visual model. Keep nearby solids unmodified."""
    center = (q[:, :2].min(axis=0)+q[:, :2].max(axis=0))/2
    with np.load(scene/'solids.npz', allow_pickle=False) as data:
        def near(x):
            return (np.abs(x[:, :2]-center) < 6.).all(axis=1)
        fields = near(data['origins'])
        np.savez(out/'solids.npz', boxes=data['boxes'][near(data['boxes'])],
                 roofs=data['roofs'][near(data['roofs'])], origins=data['origins'][fields],
                 fields=data['fields'][fields])
    ground, roof = build(out, out, number, visual=False)
    physical = ET.parse(out/f'{number}.xml').getroot()
    root = model_root(True)
    body = root.find('worldbody')
    body.remove(body.find("geom[@name='floor']"))
    body.extend(physical.findall('worldbody/geom'))
    for field in physical.findall('asset/hfield'):
        field.set('file', str((out/field.get('file')).resolve()))
        root.find('asset').append(field)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    studio(m)
    m.material('slab').rgba[:3] = [.85,.83,.80]
    m.geom_rgba[m.geom_group==5, :3] = [.84,.82,.77]
    m.geom_rgba[m.geom_group==1, :3] = [.59,.66,.80]
    m.vis.headlight.ambient[:] = [.46,.49,.56]
    m.vis.global_.fovy = 32
    return m, ground, roof


def cameras(q, route, offset, pitch, arm):
    eye = np.column_stack([smooth(col, 15) for col in q[:, :3].T])
    axis = np.array([np.cos(route[2]), np.sin(route[2])])
    eye[:, :2] += axis*.07
    eye[:, 2] -= .061
    return [camera(p, np.degrees(route[2])+offset, pitch, arm) for p in eye]


def frame(r, m, d, opt, q, cam):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    r.update_scene(d, cam, scene_option=opt)
    az = np.radians(cam.azimuth)
    sun = [.56*np.cos(az)-.51*np.sin(az), .56*np.sin(az)+.51*np.cos(az), -1.]
    illuminate(r, cam, 4., sun, [.87, .78, .65])
    rgb = r.render()
    rgb[(rgb == 0).all(axis=2)] = [195, 216, 236]
    return Image.fromarray(rgb)


W, H = 1600, 900
V = (752, 432)
INK, SUB, PAPER = '#122c3d', '#425e6d', '#f5f8f8'
AGENTS = (('initial','原有 PPO 步态', '#ad5d2b'), ('best','再训练 PPO 步态', '#007c72'))
LOW = {1:(1,'低顶通道',75.,1.,1.43), 7:(7,'低顶通道',107.,-2.,1.46)}
RISE = (62,'起伏岩坡',120.,-10.,1.67)


def load(data, route, key):
    ticks = int(data[key+'_ticks'][route])
    summary = data[key+'_terminal'][route]
    q = data[key+'_q'][route, :ticks+1]
    if not (np.isfinite(q).all() and len(q)==ticks+1 and ticks==summary[8]):
        raise ValueError('Incomplete trajectory')
    np.testing.assert_allclose(q[0,:2],data['routes'][route,:2],atol=1e-5)
    return q, summary


def profile(q, ground, roof, route, left):
    """Section through the sampled base track. Axes are in metres."""
    x, y = np.floor(q[:, :2]*50).astype(int).T
    base, top = ground[y, x], roof[y, x]
    axis = np.array([np.cos(route[2]), np.sin(route[2])])
    progress = (q[:, :2]-q[0, :2])@axis
    tilt = np.degrees(np.arccos(np.clip(1-2*np.sum(q[:,4:6]**2,axis=1), -1, 1)))
    upper = .50 if route[4]==1 else 1.
    def point(x,z):
        return (left+56+int(684*x/3.38),807-int(np.clip(z,-.025,upper)*101/upper))
    path=[point(dx, z-base[0]) for dx,z in zip(progress, q[:,2])]
    floor=[point(dx, z-base[0]) for dx,z in zip(progress, base)]
    ceil=[point(dx, z-base[0]) for dx,z in zip(progress, top)]
    return dict(path=path, floor=floor, ceil=ceil, tilt=tilt, progress=progress,
                height=q[:,2]-base, rise=base[-1]-base[0], min_gap=min(top-base),
                upper=upper, point=point)


def background(idx, title, profiles):
    frame = Image.new('RGB', (W,H), PAPER)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0,0,W,84), INK)
    text(draw,38,42,'Go2',36,'#86ecdb',bold=True)
    text(draw,153,42,title,33,'#ffffff',bold=True)
    caption = (f"右侧轨迹最小净空 {profiles[1]['min_gap']*100:.1f} cm" if idx in LOW else
               f"右侧轨迹地面净升 {profiles[1]['rise']*100:.1f} cm")
    text(draw,365,44,caption,24,'#c2d7e2')
    text(draw,1310,44,f'测试场景 09     /     路线 {idx:02d}     /     原速',21,'#c2d7e2','rm')
    for j, (_,name,color) in enumerate(AGENTS):
        left=36+776*j
        p=profiles[j]
        draw.rectangle((left,103,left+7,131),color)
        text(draw,left+19,117,name,24,INK,bold=True)
        for x,label in zip((0,257,511),('沿程进度','基座离地高度','机身倾角')):
            text(draw,left+x,611,label,18,SUB)
        draw.line((left,682,left+752,682),'#cad7d9',1)
        point=p['point']
        for x in range(4):
            a,b=point(x,0)
            draw.line((a,706,a,b),'#d2dde1')
            text(draw,a,831,f'{x} m',15,SUB,'mm')
        for z in [0,p['upper']/2,p['upper']]:
            a,b=point(0,z)
            draw.line((a,b,left+739,b),'#d2dde1')
            text(draw,left+41,b,f'{z*100:.0f}',15,SUB,'rm')
        draw.polygon(p['floor']+[(p['floor'][-1][0],812),(left+56,812)],'#b8cacc')
        draw.line(p['floor'],'#6b8687',2)
        draw.polygon(p['ceil'] +[(p['ceil'][-1][0],706),(left+56,706)],'#c1cde4')
        for a,b in zip(p['ceil'],p['ceil'][1:]):
            if max(a[1],b[1])>706:
                draw.line((a,b),'#566f99',2)
    text(draw,36,870,'侧视图下方为各自轨迹剖面。彩线表示基座高度，纵轴单位为 cm，起点地面为零。',17,SUB)
    text(draw,1560,870,'MuJoCo     /     50 Hz 位姿记录     /     25 fps 回放',17,SUB,'rm')
    return frame


def panel(image, tile, idx, end, p, j, tick):
    _, _, color = AGENTS[j]
    left = 36+776*j
    image.paste(tile,(left,150))
    draw=ImageDraw.Draw(image)
    active = tick<end[8]
    outcome = ('行进中' if active else '已到达' if end[2] else
               '触顶终止' if end[10] else '跌倒终止' if end[11] else '终止')
    fill = SUB if active else '#007c72' if end[2] else '#a03718'
    stamp = f'{idx*.02:.2f} s    {outcome}' + (' · 定格' if not active else '')
    text(draw,left+752,117,stamp,21,fill,'rm',True)
    values=(f"{p['progress'][idx]:.2f} m",f"{100*p['height'][idx]:.1f} cm",f"{p['tilt'][idx]:.1f}°")
    for x,v in zip((0,257,511),values):
        text(draw,left+x,650,v,30,INK,bold=True)
    path=p['path'][:idx+1]
    draw.line(path,color,width=4,joint='curve')
    x,y=path[-1]
    draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline='white',width=1)


def movie(scene, replay, out, low=7):
    out.mkdir(parents=True,exist_ok=True)
    path=out/'go2-trials.mp4'
    tmp=path.with_suffix('.tmp.mp4')
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','25','-i','-','-an','-c:v','libx264','-threads','3',
         '-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-movflags','+faststart',str(tmp)]
    report=[]
    with np.load(replay,allow_pickle=False) as data, subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        if int(data['scene'])!=9 or not np.isclose(float(data['dt']),.02):
            raise ValueError('The selected shots require test scene 9 and 50 Hz recordings')
        for number,title,off,pitch,arm in (LOW[low], RISE):
            runs=[load(data, number, key) for key,_,_ in AGENTS]
            route=data['routes'][number]
            np.testing.assert_allclose(runs[0][0][0],runs[1][0][0])
            with tempfile.TemporaryDirectory(dir=out) as work:
                m,g,h=model(scene, Path(work),9,np.vstack([q for q,_ in runs]))
                d=mj.MjData(m)
                opt=mj.MjvOption()
                opt.geomgroup[:]=[1,1,1,0,1,1]
                cam=[cameras(q,route,off,pitch,arm) for q,_ in runs]
                profiles=[profile(q,g,h,route,36+j*776) for j,(q,_) in enumerate(runs)]
                bg=background(number,title,profiles)
                last_tick=max(len(q)-1 for q,_ in runs)
                report.append(dict(route=number,ticks=[len(q)-1 for q,_ in runs],
                                   ground_rise_m=float(profiles[1]['rise']),
                                   minimum_clearance_m=float(profiles[1]['min_gap'])))
                print(report[-1], flush=True)
                tiles=[None,None]
                with renderer(m,*V,3.4,film=True) as r:
                    # Trim the near foreground in the uphill view so the feet
                    # stay visible when a slab passes between camera and base.
                    if number == RISE[0]:
                        m.vis.map.znear = (arm - .52) / m.stat.extent
                    for tick in range(0,last_tick+25,2):
                        image=bg.copy()
                        draw=ImageDraw.Draw(image)
                        text(draw,1560,42,f'{min(tick,last_tick)*.02:.2f} s',34,'#ffffff','rm',True)
                        draw.rectangle((0,81,W*min(tick,last_tick)/last_tick,84),'#7ae6d2')
                        for j,(q,end) in enumerate(runs):
                            k=min(tick,len(q)-1)
                            if tick-k<2:
                                tiles[j]=frame(r,m,d,opt,q[k],cam[j][k])
                            panel(image,tiles[j],k,end,profiles[j],j,tick)
                        if tick in (0,160,220,300):
                            image.save(out/f'shot-{number}-{tick}.png')
                        ff.stdin.write(image.tobytes())
    if ff.returncode:
        raise RuntimeError('ffmpeg encoder failed')
    tmp.replace(path)
    (out/'shots.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','replay','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--low', type=int, choices=LOW, default=7,
                        help='Low clearance trial. Route 7 exits the slab. Route 1 ends below it.')
    movie(**vars(parser.parse_args()))
