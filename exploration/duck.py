"""Clearance-conditioned stance for the existing turn-adapted Go2 actor.

An analytical height schedule modifies hip and knee references through
leg IK. Only joint torques drive the base. The PPO weights stay fixed.
"""
import math

import numpy as np

from .policy import PolicyWalker, STANCE, target
from .walk import DT


FULL_HEIGHT = .40       # Nominal stance at or above this measured gap (m).
MAX_DROP = .080         # Keep room for flexing the knee during swing.
RATE = .125             # Reference change per second (m/s).
NOMINAL_POSE = target(0., 0., 0., lift=0.)


class DuckWalker(PolicyWalker):
    """Call set_clearance with a local minimum before stepping at 50 Hz."""

    wanted_stance = STANCE

    def set_clearance(self, metres):
        """Use +inf for open sky. The planner must reject impassable gaps.

        For speeds up to 0.42 m/s and a 5 Hz scan, include the region
        1.0 m ahead and 0.55 m behind so the full body clears the slab.
        """
        if math.isnan(metres) or metres < 0:
            raise ValueError('Expected a nonnegative gap in metres or +inf')
        self.wanted_stance = STANCE - min(MAX_DROP, max(0., FULL_HEIGHT - metres))

    def observation(self, cmd, lead):
        obs = super().observation(cmd, lead)
        if self.stance != STANCE:
            # The frozen network expects deviations from the training pose.
            # Shift the static joint and ground references together so that
            # intentional crouching does not look like a large tracking error.
            obs[9:21] -= target(0., 0., 0., 0., self.stance) - NOMINAL_POSE
            obs[55:] -= 6 * (STANCE - self.stance)
            np.clip(obs, -5., 5., out=obs)
        return obs

    def step(self, v, w):
        # The shared brake holds joint angles fixed. Wait for gait resumption
        # before ramping again to avoid a jump in the first moving reference.
        if abs(v) + abs(w) >= .001:
            self.stance += max(-RATE*DT, min(RATE*DT, self.wanted_stance - self.stance))
        super().step(v, w)
