"""A flat-floor Go2 trot for the exploration experiment.

The tracker accepts forward speed and yaw rate. A gait generator translates
these into four foot paths. Only joint actuator torques drive the free base.
"""
import math

import mujoco as mj
import numpy as np

from experiment import NAMES, SX, SY, ik

DT = .02
SUBSTEPS = 8
PERIOD = .36
STANCE = .65
CLEARANCE = .024
PHASE = np.array([0., .5, .5, 0.])
REST_X = .20 * SX - .01
REST_Y = .16 * SY


class Walker:
    """Track 0–0.42 m/s and ±0.65 rad/s on flat floors using simulated state."""

    def __init__(self, model, data, x=2., y=2., yaw=0.):
        if not math.isclose(model.opt.timestep * SUBSTEPS, DT):
            raise ValueError("Go2 walker requires a 2.5 ms physics timestep")
        self.m, self.d = model, data
        self.weight = model.body_mass.sum() * 9.81
        self.ids = [model.geom(s).id for s in NAMES]
        self.jac = np.zeros((3, model.nv))
        self.v = self.w = self.lift = 0.
        self.speed_correction = self.yaw_correction = 0.
        self.tick = 0
        self.work = 0.
        self.goal, _ = self._reference()
        mj.mj_resetData(model, data)
        data.qpos[:7] = [x, y, .29, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        data.qpos[7:] = self.goal
        mj.mj_forward(model, data)

    def _reference(self):
        p = (self.tick * DT / PERIOD + PHASE) % 1.
        u = np.maximum(0., (p - STANCE) / (1 - STANCE))
        # During stance the foot moves against the body's planar twist.
        # The cycloidal swing returns it to touchdown with continuous speed.
        span = PERIOD * (STANCE / 2 - p + u - np.sin(2 * np.pi * u) / (2 * np.pi))
        forward = .925 * self.v + self.speed_correction
        yaw = self.w + self.yaw_correction
        feet = np.column_stack((
            REST_X + span * (forward - yaw * REST_Y),
            REST_Y + span * yaw * REST_X,
            -.267 + self.lift * np.sin(np.pi * u) ** 2,
        ))
        # Cross-fade the vertical load between consecutive diagonal pairs.
        loads = np.clip(np.minimum(p, STANCE - p) / (STANCE - .5), 0., 1.)
        loads /= loads.sum()
        loads = self.lift / CLEARANCE * (loads - .25) + .25
        return ik(feet, np.zeros(3)), loads

    def step(self, v, w):
        """Apply a body-frame command for 20 ms, including eight physics steps."""
        m, d = self.m, self.d
        moving = abs(v) + abs(w) > .002
        # Integrate the difference between the ramped reference and measured
        # body velocity. Bound corrections and unwind them when standing.
        if moving:
            forward = d.xmat[1, ::3] @ d.qvel[:3]
            self.speed_correction = np.clip(
                self.speed_correction + DT * (self.v - forward), -.04, .04)
            self.yaw_correction = np.clip(
                self.yaw_correction + DT * (self.w - d.qvel[5]), -.08, .08)
        else:
            self.speed_correction *= .8
            self.yaw_correction *= .8

        v, w = np.clip(v, 0., .42), np.clip(w, -.65, .65)
        self.v += np.clip(v - self.v, -.03, .03)
        self.w += np.clip(w - self.w, -.06, .06)
        lift = CLEARANCE if moving else 0.
        self.lift += np.clip(lift - self.lift, -.002, .002)
        self.tick += 1
        new, loads = self._reference()
        qd = (new - self.goal) / DT

        # Map desired vertical ground reaction forces to motor torques.
        support = np.zeros(12)
        for leg, geom in enumerate(self.ids):
            mj.mj_jacGeom(m, d, self.jac, None, geom)
            support -= self.weight * loads[leg] * self.jac[2, 6:]
        feedforward = support + m.dof_damping[6:] * qd
        for i in range(SUBSTEPS):
            ref = self.goal + qd * (i * m.opt.timestep)
            tau = (200 * (ref - d.qpos[7:]) + 4 * (qd - d.qvel[6:])
                   + d.qfrc_bias[6:] + feedforward)
            d.ctrl[:] = np.clip(tau, *m.actuator_ctrlrange.T)
            self.work += np.abs(d.ctrl * d.qvel[6:]).sum() * m.opt.timestep
            mj.mj_step(m, d)
        self.goal = new
