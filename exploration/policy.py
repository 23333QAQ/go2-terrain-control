"""Use the stage-two Go2 residual actor in a moving planar reference frame."""
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .walk import Walker

ACTOR = Path(__file__).with_name('go2_actor.npz')
ADAPTED = ACTOR.with_name('turn_actor.npz')
NOMINAL = np.tile([0., .85, -1.70], 4)
STANCE = .281  # Nominal vertical hip-to-foot distance in metres.
SCALE = np.tile([.29, .45, .45], 4)
X = np.repeat(np.arange(-1, 4) * .18, 5)
Y = np.tile(np.arange(-2, 3) * .102, 5)


class Actor:
    """Torch Linear/ELU layers, evaluated without exploration noise."""
    def __init__(self, file=ACTOR):
        with np.load(file, allow_pickle=False) as state:
            self.layers = [(state[f'{i}.weight'], state[f'{i}.bias']) for i in (0,2,4,6)]

    def __call__(self, observation):
        x = np.asarray(observation, np.float32)
        for w,b in self.layers[:-1]:
            x = w @ x + b
            negative = x < 0
            x[negative] = np.expm1(x[negative])
        w,b = self.layers[-1]
        return np.clip(w @ x+b, -1., 1.)


def target(phase, stride, turn, lift=.071, stance=STANCE):
    """Training template plus the foot velocity induced by the commanded yaw."""
    out = np.empty(12)
    for leg in range(4):
        p = (phase + (0. if leg in (0,3) else .5)) % 1.
        u = (p-.58)/.42
        s = .5-p/.58 if p<.58 else u-math.sin(2*math.pi*u)/(2*math.pi)-.5
        x = (stride-turn*(.15 if leg%2==0 else -.15))*s
        z = stance - (lift*math.sin(math.pi*u)**2 if u>0 else 0.)
        knee = -math.acos(np.clip((x*x+z*z)/(2*.213**2)-1.,-.99,.99))
        out[3*leg] = (.046 if leg%2==0 else -.046) + turn*(.19 if leg<2 else -.19)*s/z
        out[3*leg+1] = math.atan2(-x,z)-knee*.5
        out[3*leg+2] = knee-.00939
    return out


class PolicyWalker(Walker):
    """Frozen stage-two or turn-adapted residuals. No forces applied to the base."""
    def __init__(self, model, data, height, x=2., y=2., yaw=0., *, frozen=False):
        super().__init__(model,data,x,y,yaw)
        self.height = height
        self.stance = STANCE
        self.physics_step = mj.mj_step
        self.terrain_lift = False
        self.frozen = frozen
        self.actor = Actor(ACTOR if frozen else ADAPTED)
        self.obs = np.empty(80,np.float32)
        self.last = np.zeros(12)
        self.active = False
        self.heading = yaw
        self.brake = 0
        self.anchor = (x, y, yaw)
        self.recovery = self.recovery_ticks = self.unpin_ticks = 0
        self.d.qpos[2] = .307
        self.d.qpos[7:] = target(0.,0.,0.)
        mj.mj_forward(model,data)

    def observation(self, cmd, lead):
        d,m,o = self.d,self.m,self.obs
        a = d.xmat[1]
        v,q = d.qvel,d.qpos
        phase = self.tick % 25 / 25
        yaw = math.atan2(a[3],a[0])
        c,s = math.cos(yaw+lead), math.sin(yaw+lead)
        o[:3] = (2*(c*v[0]+s*v[1]),2*(-s*v[0]+c*v[1]),2*v[2])
        o[3:6] = v[3:6]*.25
        o[6:9] = a[6:9]
        o[9:21] = q[7:]-NOMINAL
        o[21:33] = v[6:]*.055
        o[33:45] = self.last
        o[45:49] = 0
        for g1,g2 in d.contact.geom:
            if g1<0 or g2<0 or (m.geom_bodyid[g1] and m.geom_bodyid[g2]):
                continue
            foot = g1 if m.geom_bodyid[g1] else g2
            if foot in self.ids:
                o[45+self.ids.index(foot)] = 1.
        o[49:55] = (math.sin(2*math.pi*phase),math.cos(2*math.pi*phase),cmd*2,
                    0. if self.frozen else -.4*self.w, -math.sin(lead),math.cos(lead))
        heights = self.height(q[0]+X*c-Y*s, q[1]+X*s+Y*c)
        o[55:] = (heights-q[2]+.29)*6
        return np.clip(o,-5.,5.)

    def step(self, v, w):
        m,d = self.m,self.d
        self.active = True
        self.v = float(np.clip(v,0,.42))
        self.w += float(np.clip(w-self.w,-.10,.10))
        cmd = self.v
        self.brake = self.brake+1 if abs(v)+abs(w) < .001 else 0
        if self.brake:
            self.active = False
            if self.brake == 1:
                self.stand = d.qpos[7:].copy()
            for _ in range(8):
                tau = 170*(self.stand-d.qpos[7:]) - 5*d.qvel[6:] + d.qfrc_bias[6:]
                d.ctrl[:] = np.clip(tau,*m.actuator_ctrlrange.T)
                self.work += np.abs(d.ctrl * d.qvel[6:]).sum() * m.opt.timestep
                self.physics_step(m,d)
            return
        a = d.xmat[1]
        yaw = math.atan2(a[3],a[0])
        error = (self.heading-yaw+math.pi)%(2*math.pi)-math.pi
        error = float(np.clip(error,-.26,.26))
        self.heading = yaw+error+.02*self.w
        steer = float(np.clip(.7*self.w+1.35*error,-.68,.68))
        lead = .25*self.w + error
        self.last = self.actor(self.observation(cmd,lead))
        phase = self.tick%25/25
        stride,turn = cmd*.29, steer*.29
        # Measure actual motion over two gait cycles. A toe wedged at an
        # edge can keep oscillating without any forward or angular progress.
        if self.tick % 50 == 0:
            x0, y0, a0 = self.anchor
            self.anchor = (d.qpos[0], d.qpos[1], yaw)
            dx = math.hypot(d.qpos[0]-x0, d.qpos[1]-y0)
            da = abs(math.remainder(yaw-a0, 2*math.pi))
            if self.tick and dx < .105 and da < .22:
                self.recovery = 50
        lift = .071
        if self.terrain_lift:
            # The same 25 height probes seen by the actor. Add swing clearance
            # for an upcoming step or seam, with less knee travel in a crouch.
            span = float(np.ptp(self.obs[55:]))/6
            lift += min(.022, max(0., span-.006), max(0., self.stance-.22))
        if self.recovery:
            lift += .034
            self.recovery -= 1
            self.recovery_ticks += 1
        goal = target(phase,stride,turn,lift,self.stance)
        prev = target((phase+.96)%1.,stride,turn,lift,self.stance)
        goal += 1.6*(goal-prev)+self.last*SCALE
        goal = np.clip(goal,m.jnt_range[1:,0]+.01,m.jnt_range[1:,1]-.01)
        # During swing a foot pinched between two slabs cannot be pulled
        # out by aiming farther forward. Unload it vertically via J^T.
        stuck = []
        for leg,g in enumerate(self.ids):
            p = (phase + (0. if leg in (0,3) else .5)) % 1.
            if .62 <= p < .86 and np.count_nonzero(d.contact.geom == g) >= 2:
                stuck.append((g,3*leg))
        self.unpin_ticks += int(bool(stuck))
        for i in range(8):
            tau = 100*(goal-d.qpos[7:]) - 1.4*d.qvel[6:]
            for g,j in stuck:
                if np.count_nonzero(d.contact.geom == g) >= 2:
                    mj.mj_jacGeom(m,d,self.jac,None,g)
                    tau[j:j+3] = (120 if self.recovery else 95)*self.jac[2,6+j:9+j] - .6*d.qvel[6+j:9+j]
            d.ctrl[:] = np.clip(tau, *m.actuator_ctrlrange.T)
            self.work += np.abs(d.ctrl * d.qvel[6:]).sum() * m.opt.timestep
            self.physics_step(m,d)
        self.tick += 1
