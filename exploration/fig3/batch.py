"""Vectorized MuJoCo stepping for ten independent Fig. 3 scenes."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

P = Path(os.environ['P']).resolve()
DATA = Path(os.getenv('SIM_MAPS', P/'data'))
OBS, ACT, INFO, NQ, HORIZON = 106, 13, 16, 19, 500
FIELDS = ('reward', 'done', 'success', 'travel_m', 'tilt_rad', 'speed_error',
          'yaw_rate_error', 'failed', 'ticks', 'return', 'roof_hit', 'fall',
          'progress_m', 'length_m', 'difficulty', 'drop_m')
lib = ct.CDLL(str(P/'sim.so'))
I, V = ct.c_int, ct.c_void_p
lib.init.argtypes = [ct.c_char_p, I, I, I]
lib.init.restype = I
lib.reset.argtypes = [I, I, I, I, V]
lib.advance.argtypes = [I, I, I, I, V, V, V, V]
lib.get_pose.argtypes = [I, I, V]
lib.reset.restype = lib.advance.restype = lib.get_pose.restype = None


def init(n, threads, seed):
    if lib.init(os.fsencode(DATA), n, threads, seed):
        raise RuntimeError(f'Failed to initialize MuJoCo on {DATA}')


def single_scene(path, n, threads):
    lib.init_scene.argtypes = [ct.c_char_p, I, I]
    lib.init_scene.restype = I
    if lib.init_scene(os.fsencode(path), n, threads):
        raise RuntimeError(f'Failed to initialize MuJoCo on {path}')
    return Batch(n, test=2)


class Batch:
    """The simulator reuses all buffers. Copy any observations kept across ticks."""
    def __init__(self, n, offset=0, test=0):
        self.n, self.offset, self.test = n, offset, test
        self.obs = np.empty((n, OBS), np.float32)
        self.info = np.empty((n, INFO), np.float32)
        self.q = np.empty((n, NQ), np.float64)

    def reset(self, level):
        lib.reset(self.offset, self.n, level, self.test, self.obs.ctypes.data)
        if self.test:
            lib.get_pose(self.offset, self.n, self.q.ctypes.data)
        return self.obs

    def step(self, action, level):
        if (action.shape != (self.n, ACT) or action.dtype != np.float32
                or not action.flags.c_contiguous):
            raise ValueError('Expected a contiguous n x 13 float32 action array')
        lib.advance(self.offset, self.n, level, self.test, action.ctypes.data,
                    self.obs.ctypes.data, self.info.ctypes.data,
                    self.q.ctypes.data if self.test else None)
        return self.obs, self.info
