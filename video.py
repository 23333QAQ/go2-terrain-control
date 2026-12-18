"""Render the two 8 cm trials side by side from their original state histories."""
import os
import subprocess
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from experiment import ROOT, DT, R, EDGE, metrics, model, mj, np

OUT = ROOT/'results'
W,H,FPS=1440,810,25
FG='#172c38'
MUTED='#49616d'
TEAL='#006e67'
RUST='#b6462a'
FONT=os.getenv('GO2_FONT', '/System/Library/Fonts/Hiragino Sans GB.ttc')

@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(FONT, size, index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT, size)

def render():
    logs=[]
    for name in ['fixed','adaptive']:
        with np.load(OUT/(name+'.npz')) as f:
            logs.append({k:f[k] for k in ['qpos','pitch','roll','feet','platform_contact']})
    passed=[metrics(log,8,bool(j),'firm')['passed'] for j,log in enumerate(logs)]
    m=model(.08)
    d=mj.MjData(m)
    cam=mj.MjvCamera()
    cam.distance=1.85
    cam.azimuth=108
    cam.elevation=-18
    canvas=Image.new('RGB',(W,H),'#f7f9fa')
    draw=ImageDraw.Draw(canvas)
    def text(x,y,s,sz,c=FG,b=False,anchor='lm'):
        draw.text((x,y),s,font=font(sz,b),fill=c,anchor=anchor)
    text(36,42,'Go2 跨越 8 cm 凸台',34,b=True)
    text(36,87,'相同落脚点、步序和关节控制参数，仅改变摆动足的竖直轨迹',22,MUTED)
    text(W-36,43,'MUJOCO    /    GO2',21,TEAL,True,'rm')
    duration=len(logs[0]['qpos'])*DT
    # Show the first swing at quarter speed, then accelerate the traverse.
    ts=np.concatenate([np.arange(start,end,r/FPS) for start,end,r in [(0,1.8,1.5),(1.8,2.32,.25),(2.32,duration,1.6)]])
    ts=np.insert(ts,57,np.full(30,2.06))
    ts=np.r_[ts,np.full(45,duration-DT)]
    colors=[RUST,TEAL]
    for j,log in enumerate(logs):
        left=36+j*696
        col=colors[j]
        draw.rectangle([left,121,left+6,149],col)
        text(left+20,136,['固定抬脚余量','地形自适应抬脚'][j],26,col,True)
        text(left+672,136,['两端插值 + 3.5 cm','较高端再抬 3.5 cm'][j],20,MUTED,False,'rm')
        text(left,571,'前进距离',21,MUTED)
        text(left+225,571,'横滚角',21,MUTED)
        text(left+445,571,'俯仰角',21,MUTED)
        text(left,632,'机身横滚角',19,FG,True)
        text(left+672,632,'0 – 20 s',18,MUTED,False,'rm')
        for val in (30,0,-30):
            y=710-val*1.55
            text(left+49,y,str(val)+'°',17,MUTED,False,'rm')
            draw.line((left+65,y,left+672,y),'#b8c7ce' if val==0 else '#dce4e8',2)
    dest=OUT/'Go2-8cm.mp4'
    with mj.Renderer(m,360,672) as renderer, subprocess.Popen(
        ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-crf','17','-pix_fmt',
         'yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE) as proc:
        cache={}
        for f,t in enumerate(ts):
            k=min(round(t/DT),len(logs[0]['qpos'])-1)
            if k not in cache or f==87:
                frame=canvas.copy()
                draw=ImageDraw.Draw(frame)
                slow=1.8<=t<2.32
                speed='定格' if 57<=f<=86 else '结束' if t>=duration-DT else '0.25×' if slow else '1.5×' if t<1.8 else '1.6×'
                text(W-36,87,f'{t:05.2f} s     /     {speed}',22,MUTED,False,'rm')
                for j,log in enumerate(logs):
                    left=36+j*696
                    col=colors[j]
                    d.qpos[:]=log['qpos'][k]
                    mj.mj_forward(m,d)
                    cam.lookat[:]=[d.qpos[0]+.05,d.qpos[1],.205]
                    renderer.update_scene(d,cam)
                    frame.paste(Image.fromarray(renderer.render()),(left,168))
                    dx=d.qpos[0]-log['qpos'][0,0]
                    text(left+197,571,f'{dx:.2f} m',25,FG,True,'rm')
                    text(left+404,571,f'{log["roll"][k]:+.1f}°',25,FG,True,'rm')
                    text(left+652,571,f'{log["pitch"][k]:+.1f}°',25,FG,True,'rm')
                    ids=np.r_[np.arange(0,k,8),k].astype(int)
                    pts=list(zip(left+65+607*ids*DT/20,710-log['roll'][ids]*1.55))
                    if len(pts)>1: draw.line(pts,fill=col,width=3)
                    x,y=pts[-1]
                    draw.ellipse((x-5,y-5,x+5,y+5),fill=col)
                    if 1.8<=t<=2.76:
                        # Use measured sole coordinates in the first left-front swing.
                        draw.rectangle((left,610,left+676,763),fill='#f7f9fa')
                        text(left,631,'左前足底高度',19,FG,True)
                        text(left+672,631,'水平位置  20 – 40 cm',18,MUTED,False,'rm')
                        def pt(point):
                            return (left+75+(point[0]-.20)*2800,751-(point[2]-R)*770)
                        draw.rectangle((left+355,751-.08*770,left+672,751),fill='#d9e8e9')
                        draw.line((left+60,751,left+355,751,left+355,751-.08*770,left+672,751-.08*770),'#456b72',2)
                        text(left+659,721,'8 cm',17,MUTED,False,'rm')
                        text(left+47,751,'0',17,MUTED,False,'rm')
                        text(left+47,689,'8',17,MUTED,False,'rm')
                        text(left+47,658,'cm',16,MUTED,False,'rm')
                        pts=[pt(p) for p in log['feet'][915:min(1146,k+1),0]]
                        if len(pts)>1: draw.line(pts,fill=col,width=4)
                        if pts:
                            x,y=pts[-1]
                            draw.ellipse((x-6,y-6,x+6,y+6),fill=col)
                    if 2.03<=t<=2.25:
                        if log['platform_contact'][k,0]:
                            label='左前足提前碰到台阶'
                        elif log['feet'][k,0,0]>=EDGE:
                            label='左前足越过上边缘'
                        else:
                            label='左前足抬升'
                    elif k==len(logs[0]['qpos'])-1:
                        label='通过' if passed[j] else '未通过'
                    else:
                        label=''
                    if label:
                        draw.rounded_rectangle([left+14,181,left+20+len(label)*20+22,219],6,fill=col)
                        text(left+27,200,label,20,'white',True)
                text(36,789,'已知地形  /  单腿依次摆动  /  关节 PD + 支撑力前馈  /  较硬足底接触模型',17,MUTED)
                if k==len(logs[0]['qpos'])-1: cache[k]=frame
                if f==57:
                    cache[k]=frame
                    frame.save(OUT/'first-step.png')
                if k==len(logs[0]['qpos'])-1:
                    frame.save(OUT/'finish.png')
            else: frame=cache[k]
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('Video encoding failed')
    print(dest)
if __name__=='__main__':
    render()
