"""Torque-only Go2 control with the frozen Fig. 3 policy or its predecessor."""
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from ..policy import Actor, PolicyWalker, SCALE, STANCE, X, Y, target

CHECKPOINT = Path(__file__).resolve().parents[2] / 'results/yaoqi/fig3/checkpoints/fig3_actor.npz'
HEAD_X = X * (.31 / .18)
HIP = np.repeat([-.22, 0., .22], 3)
SIDE = np.tile([-.16, 0., .16], 3)


def knee_angle(stance):
    return math.acos(stance**2 / (2 * .213**2) - 1.)


class Walker(PolicyWalker):
    """One call to step(v, w) drives twelve motors for 20 ms.

    The controller observes joint states, base motion, contact and two 5x5
    local probe arrays. Only the constructor initializes a free-base pose.
    contacts holds the union of geom pairs across eight physics substeps.
    drop is the filtered crouch reference in metres, not a sensor reading.
    """
    def __init__(self, m, d, ground, roof, x, y, yaw, *, policy='fig3', guarded=False):
        super().__init__(m, d, ground, x, y, yaw)
        if policy not in ('original','rule','fig3'):
            raise ValueError(policy)
        self.policy = policy
        self.guarded = guarded
        self.crouch_floor = 0.
        self.roof = roof
        self.drop = 0.
        self.contacts = set()
        self.physics_step = self._substep
        self.inputs = np.empty(106, np.float32)
        if policy=='fig3':
            self.actor = Actor(CHECKPOINT)
        c, s = math.cos(yaw), math.sin(yaw)
        d.qpos[2] = .307 + float(np.max(ground(x + HIP*c - SIDE*s, y + HIP*s + SIDE*c)))
        mj.mj_forward(m, d)

    def _substep(self, m, d):
        mj.mj_step(m, d)
        self.contacts.update(map(tuple, d.contact.geom.tolist()))

    def _inputs(self, yaw, lead):
        # Match the stance-relative coordinates in fig3/sim.cpp.
        o = self.inputs
        o[:80] = super().observation(self.v, lead)
        shift = knee_angle(STANCE-self.drop) - knee_angle(STANCE)
        o[10:21:3] -= .5*shift
        o[11:21:3] += shift
        o[55:80] -= 6.*self.drop
        c, s = math.cos(yaw+lead), math.sin(yaw+lead)
        x = self.d.qpos[0] + HEAD_X*c - Y*s
        y = self.d.qpos[1] + HEAD_X*s + Y*c
        o[80:105] = np.clip((.40-(self.roof(x,y)-self.height(x,y)))/.08, 0., 1.)
        o[105] = self.drop/.08
        return np.clip(o, -5., 5.)

    def step(self, v, w):
        self.contacts.clear()
        if abs(v)+abs(w) < .001:
            super().step(v, w)
            return
        self.active = True
        self.brake = 0
        m, d = self.m, self.d
        self.v = float(np.clip(v, 0., .42))
        self.w += float(np.clip(np.clip(w,-.65,.65)-self.w, -.10, .10))
        yaw = math.atan2(d.xmat[1,3], d.xmat[1,0])
        err = float(np.clip(math.remainder(self.heading-yaw, 2*math.pi), -.26, .26))
        self.heading = yaw + err + .02*self.w
        steer = float(np.clip(.7*self.w + 1.35*err, -.68, .68))
        obs = self._inputs(yaw, .25*self.w+err)
        # Both baselines share the same reference gait and adaptive swing lift.
        if self.policy=='fig3':
            action = self.actor(obs)
            self.last = action[:12]
            crouch = max(0.,float(action[12]))
            if self.guarded:
                # Enforce a minimum crouch from the same local probes the
                # policy sees. Release it slowly when a turn rotates the probes.
                need = float(obs[80:105].max())
                self.crouch_floor = max(min(1., need*1.35), self.crouch_floor-.02)
                crouch = max(crouch, self.crouch_floor)
        else:
            self.last = self.actor(obs[:80])
            crouch = float(obs[80:105].max()) if self.policy=='rule' else 0.
        self.drop += float(np.clip(.08*crouch-self.drop, -.0025, .0025))
        self.stance = STANCE - self.drop
        span = float(np.ptp(obs[55:80]))/6.
        lift = .071 + min(.054, max(0., span-.006), max(0., self.stance-.20))
        phase = self.tick%25/25
        args = self.v*.29, steer*.29, lift, self.stance
        goal = target(phase, *args)
        prev = target((phase+.96)%1., *args)
        goal += 1.6*(goal-prev) + self.last*SCALE
        goal = np.clip(goal, m.jnt_range[1:,0]+.01, m.jnt_range[1:,1]-.01)
        for _ in range(8):
            tau = 100*(goal-d.qpos[7:]) - 1.4*d.qvel[6:]
            d.ctrl[:] = np.clip(tau, *m.actuator_ctrlrange.T)
            self.work += np.abs(d.ctrl*d.qvel[6:]).sum()*m.opt.timestep
            self.physics_step(m,d)
        self.tick += 1
