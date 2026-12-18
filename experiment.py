"""Go2 on a raised platform. SI units. Feet ordered FL FR RL RR."""
import csv
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parent
NAMES = ('FL', 'FR', 'RL', 'RR')
SX, SY = np.array([1, 1, -1, -1]), np.array([1, -1, 1, -1])
MOUNTS = np.column_stack([.1934*SX, .0465*SY, np.zeros(4)])
R, DT = .022, .002
EDGE, END = .30, .70
CLEAR = .035
# Footstep placement avoids the platform edges by 10 cm.
STRIDE = .20
N_CYCLES = 5

def model(height, contact="firm"):
    folder = ROOT/'unitree_go2'
    xml = ET.parse(folder/'go2.xml')
    xml.find('compiler').set('meshdir', str(folder/'assets'))
    world, assets = xml.find('worldbody'), xml.find('asset')
    ET.SubElement(assets, 'texture', type='2d', builtin='checker', name='tile',
                  width='256', height='256', rgb1='.83 .87 .89', rgb2='.88 .91 .93')
    ET.SubElement(assets, 'material', name='floor', texture='tile', texrepeat='2 2', texuniform='true')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='0 0 .1', material='floor')
    if height > 0:
        ET.SubElement(world, 'geom', name='platform', type='box', pos=f'{(EDGE+END)/2} 0 {height/2}',
                      size=f'{(END-EDGE)/2} .58 {height/2}', rgba='.16 .46 .51 1')
    ET.SubElement(world, 'light', pos='0 -1.4 3', dir='0 .45 -1', directional='true',
                  diffuse='.65 .65 .65', specular='.1 .1 .1')
    vis = ET.SubElement(xml.getroot(),'visual')
    ET.SubElement(vis,'global',offwidth='1280',offheight='720',fovy='30')
    ET.SubElement(vis,'quality',offsamples='4',shadowsize='2048')
    m = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding='unicode'))
    if contact == "firm":
        # Keep the toe from sinking as far into the floor as with the soft pad.
        for name in NAMES:
            m.geom(name).solref[0] = .008
            m.geom(name).solimp[:3] = [.90,.95,.001]
    elif contact != "original":
        raise ValueError(contact)
    assert m.opt.timestep == DT
    return m

def ik(feet, body):
    """Analytic abduction, thigh and knee. Backward knee branch.
    Body reference is level. Includes Go2's -2 mm foot geom x offset.
    """
    x, y, z = (feet - body - MOUNTS).T
    offset = .0955*SY
    d = np.sqrt(y*y + z*z - offset**2)
    abd = np.arctan2(y, -z) - np.arctan2(offset, d)
    a, b = .213, np.hypot(.213, .002)
    c = (x*x + d*d - a*a - b*b)/(2*a*b)
    if not np.all(np.abs(c) <= 1):
        raise ValueError('Foot outside reachable workspace')
    knee = -np.arccos(c)
    thigh = np.arctan2(-x, d) - np.arctan2(b*np.sin(knee),a+b*np.cos(knee))
    return np.column_stack([abd, thigh, knee-np.arctan2(.002,.213)]).ravel()

def ease(t):
    u = np.clip(t,0.,1.)
    return u**3*(10+u*(-15+6*u))

def plan(height, adaptive, body_z=.286):
    """Shift weight into a support triangle, then move only the unloaded foot."""
    feet = np.column_stack([.20*SX, .156*SY, np.full(4,R)])
    weight = np.full(4,.25)
    pieces = []
    def segment(duration, new_weights, leg=-1):
        n = round(duration/DT)
        t = np.arange(n)/n
        s = ease(t)
        supports = weight + s[:,None]*(new_weights-weight)
        path = np.repeat(feet[None],n,axis=0)
        if leg >= 0:
            x0, _, z0 = feet[leg]
            x1 = x0+STRIDE
            z1 = R + (height if EDGE < x1 < END else 0.)
            path[:,leg,0] = x0 + STRIDE*s
            if adaptive and abs(z1-z0)>1e-9:
                # Put the apex over the edge; lift early, descend late.
                peak = max(z0,z1) + CLEAR
                path[:,leg,2] = z0+(peak-z0)*ease(t*2)+(z1-peak)*ease(2*t-1)
            else:
                path[:,leg,2] = z0+(z1-z0)*s + CLEAR*(1-np.cos(2*np.pi*t))/2
            feet[leg] = [x1,feet[leg,1],z1]
        weight[:] = new_weights
        pieces.append((path,supports,np.full(n,leg)))
    segment(.45,weight.copy())
    for i in [2,0,3,1]*N_CYCLES:
        loads = np.full(4,.4)
        loads[i], loads[3-i] = 0.,.2
        segment(.72 if i>=2 else .20, loads)
        segment(.46,loads,i)
    segment(.55,np.full(4,.25))
    segment(.55,weight.copy())
    path, loads, swing = (np.concatenate(parts) for parts in zip(*pieces))
    body = (loads[:,:,None]*path).sum(axis=1)
    body[:,0] -= .01
    body[:,2] += body_z-R
    q = np.array([ik(f,b) for f,b in zip(path,body)])
    return body,path,loads,swing,q,np.gradient(q,DT,axis=0)

def run(m, height, adaptive, body_z=.286):
    body, path, loads, swing, q, v = plan(height, adaptive,body_z)
    d = mj.MjData(m)
    ids = np.array([m.geom(s).id for s in NAMES])
    if not np.all((q >= m.jnt_range[1:,0]) & (q <= m.jnt_range[1:,1])):
        raise ValueError('Reference trajectory violates joint limits')
    d.qpos[:3],d.qpos[7:] = body[0],q[0]
    mj.mj_forward(m,d)
    assert np.max(np.abs(d.geom_xpos[ids]-path[0])) < 1e-7
    jac = np.zeros((3,m.nv))
    acc = []
    platform_contact = np.zeros((len(q),4), dtype=bool)
    block = m.geom("platform").id if height > 0 else -1
    total = m.body_mass.sum()*9.81
    for k in range(len(q)):
        # Tau = position/velocity PD + model terms - sum(J^T F_ground).
        # The load schedule requests only vertical forces, not a friction-cone QP.
        tau = 180*(q[k]-d.qpos[7:]) + 4*(v[k]-d.qvel[6:]) + d.qfrc_bias[6:] + 2*v[k]
        for leg,geom in enumerate(ids):
            mj.mj_jacGeom(m,d,jac,None,geom)
            tau -= (total*loads[k,leg])*jac[2,6:]
        d.ctrl[:] = np.clip(tau,*m.actuator_ctrlrange.T)
        acc.append(np.r_[d.qpos, d.geom_xpos[ids].ravel(), d.ctrl])
        mj.mj_step(m,d)
        # mj_step leaves contacts for the state used at this step.
        if block >= 0:
            for contact in d.contact:
                a, b = contact.geom
                if a == block or b == block:
                    platform_contact[k] |= ids == (a if b == block else b)
    a = np.array(acc)
    qpos = a[:,:19]
    xyz = a[:,19:31].reshape((-1,4,3))
    qw,qx,qy,qz = qpos[:,3:7].T
    roll = np.degrees(np.arctan2(2*(qw*qx+qy*qz),1-2*(qx*qx+qy*qy)))
    pitch = np.degrees(np.arcsin(np.clip(2*(qw*qy-qx*qz),-1,1)))
    return dict(qpos=qpos, feet=xyz, torques=a[:,31:], ref_foot=path, ref_body=body,
                qref=q,swing=swing,roll=roll,pitch=pitch,platform_contact=platform_contact)

def metrics(log, cm, adaptive, contact):
    x = log['qpos'][:,0]
    dx = x[-1]-x[0]
    roll = abs(log['roll']).max()
    pitch = abs(log['pitch']).max()
    # Outcome rule for this particular 1 m course.
    rear = log['feet'][-1,:,0].min()-R
    ok = dx>=.9 and rear>END and max(roll,pitch)<30
    row = dict(contact=contact,height_cm=cm,mode='adaptive' if adaptive else 'fixed',
               passed=int(ok), displacement_m=round(dx,4),max_roll_deg=round(roll,3),
               max_pitch_deg=round(pitch,3),min_final_foot_x_m=round(rear,4))
    return row

def compare():
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    rows=[]
    for contact in ['firm','original']:
        for cm in [0,2,4,6,8]:
            h=cm/100
            m=model(h,contact)
            for adaptive in [False,True]:
                log=run(m,h,adaptive)
                row=metrics(log,cm,adaptive,contact)
                rows.append(row)
                print(row,flush=True)
                if cm==8 and contact=='firm':
                    np.savez_compressed(out/(row['mode']+'.npz'),**log)
                if cm==0:
                    if not adaptive:
                        flat=log['qpos']
                    else:
                        np.testing.assert_allclose(flat,log['qpos'],atol=1e-9)
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == '__main__':
    compare()
