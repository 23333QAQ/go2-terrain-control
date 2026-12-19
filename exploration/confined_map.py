"""Write a standalone Chinese comparison of measured Go2 maps and motion."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np


MODES = ('planar', 'terrain', 'cautious', 'adaptive')


def trial(folder, seed, mode):
    scores = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    if (scores['seed'], scores['mode']) != (seed, mode):
        raise ValueError(f'Unexpected trial in {folder}')
    with np.load(folder / 'trace.npz', allow_pickle=False) as data:
        times, grid = data['time'], data['grid']
        cells, values, offsets = data['cells'], data['values'], data['offsets']
        top, floor = data['headroom'], data['elevation']
        low = data['clearance']
        if (grid.shape != (300, 400) or grid.shape != top.shape or floor.shape != grid.shape
                or np.any(np.diff(times) <= 0) or times[0] != 0
                or abs(times[-1] - scores['elapsed_s']) > .011
                or abs(data['coverage'][-1] - scores['reachable_coverage']) > 1e-6
                or offsets.shape != (len(times)+1,) or offsets[0] or np.any(np.diff(offsets) < 0)
                or offsets[-1] != len(cells) or len(values) != len(cells)
                or np.any((cells < 0) | (cells >= grid.size)) or not np.isin(values, [0, 1, 2]).all()):
            raise ValueError(f'Invalid map deltas, dimensions, time or coverage in {folder}')
        contact = data['roof_contact'] if 'roof_contact' in data else np.zeros_like(times)
        if (contact.shape != times.shape or np.any(np.diff(contact) < 0)
                or ('roof_contact' in data and contact[-1] != scores['roof_ticks'])):
            raise ValueError(f'Invalid contact trace in {folder}')
        # Frame fields in ms, mm, milliradians, phase, mm, millionths, edit count,
        # local headroom in mm (-1 for open air), reference stance in mm,
        # cumulative contact ticks, and unrounded crouching classification.
        frames = np.column_stack((times, data['pose'], data['phase'], data['distance'],
                                  data['coverage'], offsets[1:], np.where(np.isposinf(low), -.001, low),
                                  data['stance'], contact, data['stance'] < .265))
        if not np.isfinite(frames).all():
            raise ValueError(f'Invalid movement samples in {folder}')
        units = [1000, 1000, 1000, 1000, 1, 1000, 1_000_000, 1, 1000, 1000, 1, 1]
        edits = (cells.astype(np.int64) << 2) | values
        # The static layers are rendered only for cells currently measured as free.
        def layer(array):
            return np.where((grid == 1) & np.isfinite(array),
                            np.rint(array*1000), -1).astype(int).ravel().tolist()

        return dict(frames=np.rint(frames*units).astype(np.int64).tolist(),
                    edits=edits.tolist(), top=layer(top), floor=layer(floor),
                    status=scores['status'], roof=scores['roof_ticks'], duck=scores['duck_s'],
                    under=scores.get('low_roof_s'),
                    budget=scores['budget_s'], reachable=scores['reachable_cells'])


def build(root, out, seeds=None):
    """Keep the original trials intact. Compress each scene independently."""
    if not seeds:
        seeds = sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    if not seeds:
        raise ValueError(f'No seed directories under {root}')
    data = {}
    for seed in seeds:
        runs = [trial(root / str(seed) / mode, seed, mode) for mode in MODES]
        if len({(r['budget'], r['reachable']) for r in runs}) != 1:
            raise ValueError(f'Mismatched budget or reachable area for seed {seed}')
        raw = json.dumps(runs, separators=(',', ':'), allow_nan=False).encode()
        data[seed] = base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace('__SCENES__', json.dumps(data)), encoding='utf-8')


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Go2 · 受限空间探索与建图</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172f39;--muted:#546870;--paper:#f3f5f4;--edge:#d8e1e2;--green:#067365}
body{margin:0;color:var(--ink);background:var(--paper);font:14px/1.5 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1620px,96%);margin:0 auto;padding:24px 0}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(22px,2.1vw,32px);line-height:1.35;letter-spacing:.02em}
h2{font-size:17px}
h3{font-size:clamp(14px,1.15vw,19px)}
small,footer,.muted{color:var(--muted);font-size:13px}
.row,.line,.key,.metrics,.player{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.line,.metrics{justify-content:space-between}
header{margin-bottom:20px}
header p{margin-top:5px}
.brand{font-size:.77em;color:var(--green);font-weight:750;margin-right:.65em;letter-spacing:.07em}
button,select{font:inherit;cursor:pointer;background:white;border:1px solid #cfd9db;color:var(--ink);border-radius:8px;padding:7px 12px}
button:disabled,select:disabled{opacity:.5;cursor:default}
button:hover:enabled,select:hover:enabled{border-color:var(--green)}
:focus-visible{outline:3px solid #3cc5b9;outline-offset:3px}
#layers{display:flex;border-radius:8px;border:1px solid #cfd9db;background:white;padding:2px}
#layers button{border:0;border-radius:6px;padding:5px 13px}
#layers button[aria-pressed=true],#play{background:var(--ink);color:white}
#play{min-width:76px;border-color:transparent}
#play:hover{background:var(--green)}
.card,.panel{background:white;border:1px solid var(--edge);border-radius:13px;overflow:hidden}
#maps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.card{border-top:4px solid var(--color)}
.title,.stats{padding:12px 14px}
.title{display:flex;justify-content:space-between;align-items:center;gap:6px}
.title h3{display:flex;align-items:center;gap:7px}
.tag{color:var(--color);font-weight:750;font-size:.8em}
.state{font-size:12px;background:#edf2f2;padding:3px 8px;border-radius:6px;white-space:nowrap}
.map{display:block;width:100%;height:auto;aspect-ratio:4/3;cursor:zoom-in}
#maps.focus{grid-template-columns:min(100%,800px);justify-content:center}
.focus .map{cursor:zoom-out}
.metrics{font-size:12px;color:var(--muted);gap:4px}
.metrics+.metrics{margin-top:5px}
.metrics b{font-size:14px;color:var(--ink);font-weight:600}
.metrics strong{font-size:clamp(21px,1.9vw,29px);line-height:1;color:var(--color)}
.total{border-top:1px solid #e8eded;padding-top:7px;margin-top:8px!important}
.key{gap:7px 16px;font-size:12px;color:var(--muted);margin:12px 0 16px}
.key span{white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.key i{width:13px;height:10px;border-radius:2px;box-shadow:0 0 0 1px #0001}
.key .stroke{height:3px;width:16px}
.panel{padding:13px 18px}
.player{flex-wrap:nowrap}
#time{font-weight:720;color:var(--green);font-size:16px;min-width:78px;text-align:right}
#seek{flex:1;min-width:50px;cursor:pointer;accent-color:var(--green);margin:0}
#event{color:#aa2654;white-space:nowrap}
#event:disabled{display:none}
#curve{width:100%;height:154px;display:block;cursor:crosshair;touch-action:pan-y}
section .line{margin:17px 0 7px;border-top:1px solid #e4e9e9;padding-top:14px}
#series{margin:0}
footer{margin-top:14px;line-height:1.9}
#alert{padding:20px 0}
[hidden]{display:none!important}
@media(max-width:1110px){#maps{grid-template-columns:repeat(2,minmax(0,1fr))}main{max-width:920px}.metrics strong{font-size:26px}}
@media(max-width:760px){.player{flex-wrap:wrap;gap:8px}#seek{order:6;flex:0 0 100%}#time{min-width:0}#event{padding-inline:6px}.panel{padding:10px}#maps{gap:8px}.stats,.title{padding:9px 10px}.metrics{font-size:11px}.metrics b{font-size:12px}.metrics strong{font-size:21px}}
@media(max-width:560px){#maps{grid-template-columns:1fr}#layers button{padding-inline:10px}button,select{padding:6px 8px}main{width:94%}.metrics{font-size:13px}.metrics b{font-size:14px}.title h3{font-size:17px}}
</style>
<main>
<header class="line"><div><h1><span class="brand">Go2</span>受限空间探索与建图</h1>
<p class="muted">MuJoCo 四足仿真　·　40 × 30 m　·　10 cm 栅格　·　5 Hz 建图</p></div>
<div class="row"><label>场景 <select id="seed"></select></label>
<div id="layers" aria-label="地图图层"><button>净空</button><button>高程</button><button>占据</button></div></div></header>
<p id="alert" role="status">正在读取探索记录…</p>
<div id="display" hidden>
<div id="maps"></div>
<div class="key" id="legend"></div>
<section class="panel">
<div class="player">
<button id="play">重播</button><output id="time"></output>
<input id="seek" type="range" min="0" step="1" aria-label="仿真时间">
<small id="end"></small>
<select id="speed" aria-label="播放速度"><option>1×</option><option>4×</option><option>12×</option><option selected>24×</option><option>60×</option></select>
<button id="event">定位下蹲</button><button id="last">终点</button>
</div>
<div class="line"><h2>可达区域建图覆盖率</h2><div class="key" id="series"></div></div>
<canvas id="curve" aria-label="四种方案的覆盖率随仿真时间变化，点击曲线区域跳转"></canvas>
</section>
<footer>
<p>四组同步回放。点击地图可放大，拖动进度条或点击曲线可定位。提前结束的试验保留最后一帧。</p>
<p>地图按每帧仿真扫描更新。净空和高程只在已探明的空闲栅格中叠加，使用该次试验记录的静态图层。局部净空是机身及前方观测范围内顶板底面到地面的最小垂直距离。</p>
<p>平面规划只用占据图，地形感知增加高程代价，保守绕行排除净空低于 40 cm 的栅格，自适应下蹲将通行门槛降到 31 cm。</p>
<p>位姿来自仿真。覆盖率按二维可达区域内正确标为空闲的比例离线评估。虚线表示该组已经结束。</p>
<p>全程触顶按 50 Hz 控制帧累计，红点表示检测到接触时的机身位置。下蹲按参考腿高低于 26.5 cm 统计，低顶下方时长按机身中心进入净空低于 40 cm 的区域统计。</p>
</footer></div></main>
<script>
'use strict';
const data=__SCENES__;
const el=id=>document.getElementById(id);
const names=['平面规划','地形感知','保守绕行','自适应下蹲'];
const colors=['#44619c','#a65417','#8051a6','#087767'];
const states={returned:'已返航',route_timeout:'路径超时',no_safe_start:'无安全起点',no_safe_return:'无返航路径',
    budget:'达到时限',stop_drift:'停车偏移',fall:'跌倒',roof:'顶板接触',collision:'碰撞'};
const wall='#495c66',unknown='#dce4e7',duck='#d5195c',hit='#af1414';
const keys=(items,cls='')=>items.map(([color,name])=>'<span><i class="'+cls+'" style="background:'+color+'"></i>'+name+'</span>').join('');
const buttons=[...el('layers').children];
let trials=[],now=0,end=0,layer=0,focusIdx=-1,playing=false,previous=0,token=0,events=[];
for(const seed of Object.keys(data))el('seed').add(new Option(seed,seed));
el('seed').disabled=el('seed').length<2;
el('series').innerHTML=keys(names.map((n,i)=>[colors[i],n]),'stroke');

function makeCard(run,i){
  const card=document.createElement('article');
  card.className='card';card.style.setProperty('--color',colors[i]);
  card.innerHTML='<div class="title"><h3><span class="tag">0'+(i+1)+'</span>'+names[i]+'</h3><span class="state"></span></div>'+
    '<canvas class="map" width="1000" height="750" tabindex="0" role="button" aria-label="缩放'+names[i]+'地图"></canvas>'+
    '<div class="stats"><div class="metrics"><span><strong></strong> 覆盖</span><span>行程 <b></b></span></div>'+
    '<div class="metrics"><span>局部净空 <b></b></span><span>参考腿高 <b></b></span></div>'+
    '<div class="metrics total"><span>全程触顶 <b>'+run.roof+'</b> 帧</span><span>下蹲 <b>'+run.duck.toFixed(1)+'</b> s</span></div>'+
    '<div class="metrics"><span>结束时间 <b>'+clock(run.frames.at(-1)[0])+'</b></span><span>低顶下方 <b>'+(run.under==null?'—':run.under.toFixed(1)+' s')+'</b></span></div></div>';
  el('maps').append(card);
  const map=card.querySelector('.map');
  map.onclick=()=>{focusIdx=focusIdx===i?-1:i;el('maps').classList.toggle('focus',focusIdx>=0);
      trials.forEach((v,j)=>v.card.hidden=focusIdx!==-1&&focusIdx!==j);draw()};
  map.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();map.click()}};
  const base=document.createElement('canvas');base.width=400;base.height=300;
  const ctx=base.getContext('2d');
  Object.assign(run,{card,base,ctx,view:map.getContext('2d'),img:ctx.createImageData(400,300),
      fields:card.querySelectorAll('.state,strong,b'),seen:0});
}

function paintBase(r,until){
  // Incremental layers, with an exact rebuild on seeking backwards.
  if(r.seen===until)return;
  const a=r.img.data;
  if(r.seen<0||r.seen>until){
    for(let i=0;i<a.length;i+=4){a[i]=220;a[i+1]=228;a[i+2]=231;a[i+3]=255}
    r.seen=0;
  }
  for(;r.seen<until;r.seen++){
    const packed=r.edits[r.seen],j=packed>>>2,v=packed&3;
    const k=4*((299-Math.floor(j/400))*400+j%400);
    let rgb;
    if(v===2)rgb=0x495c66;
    else if(v===0)rgb=0xdce4e7;
    else if(layer===0&&r.top[j]>=0)rgb=r.top[j]<310?0xd77357:r.top[j]<400?0xffbe5c:0xf9e8bc;
    else if(layer===1&&r.floor[j]>=0)rgb=r.floor[j]<30?0xffffff:r.floor[j]<70?0xc1e1ea:0x79aec6;
    else rgb=0xffffff;
    a[k]=rgb>>16;a[k+1]=(rgb>>8)&255;a[k+2]=rgb&255;a[k+3]=255;
  }
  r.ctx.putImageData(r.img,0,0);
}

function sample(frames){
  let lo=0,hi=frames.length;
  while(lo+1<hi){const j=(lo+hi)>>1;if(frames[j][0]<=now)lo=j;else hi=j}
  const a=frames[lo],b=frames[hi]||a,f=a===b?0:(now-a[0])/(b[0]-a[0]);
  const lerp=i=>a[i]+(b[i]-a[i])*f;
  const turn=(b[3]-a[3])/1000;
  return {lo,a,x:lerp(1)/100,y:300-lerp(2)/100,yaw:a[3]/1000+f*Math.atan2(Math.sin(turn),Math.cos(turn)),distance:lerp(5)};
}
function track(r,i){
  if(r.card.hidden)return;
  const c=r.view,frames=r.frames,{lo,a,x,y,yaw,distance}=sample(frames);
  paintBase(r,a[7]);
  c.setTransform(2.5,0,0,2.5,0,0);
  c.imageSmoothingEnabled=false;c.drawImage(r.base,0,0);
  c.lineCap=c.lineJoin='round';
  function stroke(col,w){c.strokeStyle=col;c.lineWidth=w;c.stroke()}
  c.beginPath();
  for(let n=0;n<=lo;n++){const q=frames[n];c.lineTo(q[1]/100,300-q[2]/100)}
  c.lineTo(x,y);stroke('#ffffffcf',4);stroke(colors[i],2.35);
  c.beginPath();
  for(let n=1;n<=lo;n++){
    const q=frames[n],p=frames[n-1];
    if(q[11]||p[11]){c.moveTo(p[1]/100,300-p[2]/100);c.lineTo(q[1]/100,300-q[2]/100)}
  }
  stroke(duck,3.8);
  c.fillStyle=hit;c.beginPath();
  for(let n=1;n<=lo;n++){
    const q=frames[n],p=frames[n-1];
    if(q[10]>p[10]){c.moveTo(q[1]/100+3.1,300-q[2]/100);c.arc(q[1]/100,300-q[2]/100,3.1,0,Math.PI*2)}
  }
  stroke('white',1.8);c.fill();
  c.save();
  c.translate(frames[0][1]/100,300-frames[0][2]/100);c.fillStyle='#132e39';c.fillRect(-4,-4,8,8);
  c.strokeStyle='white';c.lineWidth=1.5;c.strokeRect(-4,-4,8,8);c.restore();
  c.save();c.translate(x,y);c.rotate(-yaw);
  c.fillStyle=a[11]?duck:colors[i];
  c.beginPath();c.moveTo(11,0);c.lineTo(-7,-7);c.lineTo(-4,0);c.lineTo(-7,7);c.closePath();stroke('#fff',3.3);c.fill();c.restore();
  const [status,cov,travel,gap,height]=r.fields;
  status.textContent=lo===frames.length-1?(states[r.status]||r.status):
    lo>0&&a[10]>frames[lo-1][10]?'触顶中':a[11]?'下蹲中':a[4]?'返航中':'探索中';
  cov.textContent=a[6]<1e6&&a[6]>=999500?'>99.9%':(a[6]/1e4).toFixed(1)+'%';travel.textContent=(distance/1000).toFixed(1)+' m';
  gap.textContent=a[8]<0?'露天':(a[8]/10).toFixed(1)+' cm';
  height.textContent=(a[9]/10).toFixed(1)+' cm';
}
function clock(ms){
  ms=Math.round(ms/100)*100;
  return Math.floor(ms/60000).toString().padStart(2,'0')+':'+(ms%60000/1000).toFixed(1).padStart(4,'0');
}
function chart(){
  const target=el('curve'),ratio=Math.min(devicePixelRatio||1,2);
  const w=target.clientWidth,h=target.clientHeight;
  if(!w)return;
  if(target.width!==Math.round(w*ratio)||target.height!==Math.round(h*ratio)){
    target.width=Math.round(w*ratio);target.height=Math.round(h*ratio);
  }
  const c=target.getContext('2d');c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,w,h);
  const X=t=>42+t/Math.max(1,end)*(w-56),Y=p=>12+(1-p)*(h-39);
  c.font='12px system-ui';c.fillStyle='#546870';c.textAlign='right';
  c.lineWidth=1;
  for(let p=0;p<=1;p+=.25){
    c.fillText(p*100+'%',36,Y(p)+4);c.beginPath();c.moveTo(42,Y(p));c.lineTo(w-14,Y(p));c.strokeStyle='#e3e9ea';c.stroke();
  }
  const count=w<650?4:8;
  for(let i=0;i<=count;i++){
    const t=i/count*end;c.textAlign=i===count?'right':'center';c.fillText(clock(t).slice(0,-2),X(t),h-6);
  }
  trials.forEach((r,i)=>{
    c.strokeStyle=colors[i];c.lineWidth=2;c.beginPath();
    for(const a of r.frames)c.lineTo(X(a[0]),Y(a[6]/1e6));
    c.stroke();
    if(r.frames.at(-1)[0]<end){c.setLineDash([3,5]);c.beginPath();c.moveTo(X(r.frames.at(-1)[0]),Y(r.frames.at(-1)[6]/1e6));c.lineTo(X(end),Y(r.frames.at(-1)[6]/1e6));c.stroke();c.setLineDash([])}
  });
  c.strokeStyle='#253c44';c.lineWidth=1;c.beginPath();c.moveTo(X(now),Y(0));c.lineTo(X(now),Y(1));c.stroke();
  trials.forEach((r,i)=>{c.fillStyle=colors[i];c.beginPath();c.arc(X(now),Y(sample(r.frames).a[6]/1e6),3.7,0,2*Math.PI);c.strokeStyle='#fff';c.lineWidth=2;c.stroke();c.fill()});
}
function draw(){
  if(!trials.length)return;
  el('time').textContent=clock(now);el('seek').value=now;
  el('play').textContent=playing?'暂停':now>=end?'重播':'播放';
  trials.forEach(track);chart();
}
function pause(){playing=false;cancelAnimationFrame(token)}
function jump(t){pause();now=Math.min(end,Math.max(0,t));draw()}
function tick(stamp){
  now=Math.min(end,now+Math.max(0,Math.min(120,stamp-previous))*parseInt(el('speed').value));
  previous=stamp;if(now>=end)playing=false;draw();
  if(playing)token=requestAnimationFrame(tick);
}
el('play').onclick=()=>{
  if(playing){pause();draw();return}
  if(now>=end)now=0;previous=performance.now();playing=true;token=requestAnimationFrame(tick);
};
el('seek').oninput=e=>jump(+e.target.value);
el('event').onclick=()=>jump(events.find(t=>t>now+5)??events[0]);
el('last').onclick=()=>jump(end);
el('curve').onclick=e=>jump(end*(e.offsetX-42)/(e.currentTarget.clientWidth-56));
function chooseLayer(i){
  layer=i;buttons.forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
  const palette=[[unknown,'未知'],[wall,'墙体'],['#fff','空闲']];
  if(i===0)palette.push(['#d77357','净空 < 31 cm'],['#ffbe5c','31 ≤ 净空 < 40 cm'],['#f9e8bc','净空 ≥ 40 cm']);
  if(i===1){palette[2][1]='高程 < 3 cm';palette.push(['#c1e1ea','3 ≤ 高程 < 7 cm'],['#79aec6','高程 ≥ 7 cm'])}
  el('legend').innerHTML=keys(palette)+keys([[duck,'下蹲轨迹']],'stroke')+'<span style="color:#af1414">● 触顶位置</span><span>■ 起点　➤ 当前朝向</span>';
  trials.forEach(r=>r.seen=-1);draw();
}
buttons.forEach((b,i)=>b.onclick=()=>chooseLayer(i));
async function load(){
  pause();el('display').hidden=true;el('alert').hidden=false;el('alert').textContent='正在读取探索记录…';
  el('seed').disabled=true;
  try{
    if(!('DecompressionStream' in window))throw Error('请使用支持 gzip 解压的新版 Safari、Chrome、Firefox 或 Edge。');
    const buf=Uint8Array.from(atob(data[el('seed').value]),ch=>ch.charCodeAt(0));
    const stream=new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
    trials=await new Response(stream).json();
    end=now=Math.max(...trials.map(r=>r.frames.at(-1)[0]));el('seek').max=end;el('end').textContent='/ '+clock(end);
    focusIdx=-1;el('maps').classList.remove('focus');el('maps').replaceChildren();trials.forEach(makeCard);
    events=trials[3].frames.filter((q,j,f)=>q[11]&&(j===0||!f[j-1][11])).map(q=>q[0]);
    el('event').disabled=!events.length;
    el('display').hidden=false;el('alert').hidden=true;chooseLayer(layer);
  }catch(err){el('alert').hidden=false;el('alert').textContent='无法读取回放。'+err.message}
  finally{el('seed').disabled=el('seed').length<2}
}
el('seed').onchange=load;window.addEventListener('resize',()=>{if(!el('display').hidden)chart()});load();
</script></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Root of seed/mode trial directories')
    parser.add_argument('--out', type=Path, required=True, help='Output .html file')
    parser.add_argument('--seeds', type=int, nargs='+', help='Optional restriction to selected seeds')
    args = parser.parse_args()
    build(args.root, args.out, args.seeds)
    print(f'{args.out} · {args.out.stat().st_size:,} bytes')
