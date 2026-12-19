"""Levelled 2-D laser simulator and an inverse sensor model. World +x is east."""
import math
from pathlib import Path

import mujoco as mj
import numpy as np

RES = .1
BEAMS = 540
RANGE = 5.5
UNKNOWN, FREE, WALL = 0, 1, 2
ANGLES = np.arange(BEAMS) * (2 * np.pi / BEAMS)


def scan(model, data, pose, *, plane_z=None):
    """Only physical obstacles (geom group 0) return a beam, never the dog."""
    x, y, yaw = pose
    a = ANGLES + yaw
    rays = np.column_stack((np.cos(a), np.sin(a), np.zeros(BEAMS)))
    ranges = np.empty(BEAMS)
    ids = np.empty(BEAMS, np.int32)
    z = data.qpos[2] + .15 if plane_z is None else plane_z
    mj.mj_multiRay(model, data, np.array([x, y, z]),
                   rays.ravel(), np.array([1, 0, 0, 0, 0, 0], np.uint8),
                   True, -1, ids, ranges, None, BEAMS, RANGE)
    ranges[(ranges < 0) | (ranges > RANGE)] = RANGE
    return ranges


class Mapper:
    """Accumulate evidence from measured beam lengths and SE(2) poses only."""

    def __init__(self, width, height):
        shape = round(height / RES), round(width / RES)
        self.grid = np.zeros(shape, np.int8)
        self.evidence = np.zeros(shape, np.int16)
        self.x = (np.arange(shape[1]) + .5) * RES
        self.y = (np.arange(shape[0]) + .5) * RES

    def update(self, pose, ranges):
        x, y, yaw = pose
        h, w = self.grid.shape
        r = math.ceil(RANGE / RES) + 1
        i, j = int(y / RES), int(x / RES)
        sy = slice(max(i-r, 0), min(i+r+1, h))
        sx = slice(max(j-r, 0), min(j+r+1, w))
        dx, dy = self.x[sx] - x, self.y[sy, None] - y
        # Associate cell centres with their nearest angular sample. No evidence
        # is applied behind the first return, including at the range limit.
        k = np.rint((np.arctan2(dy, dx) - yaw) * (BEAMS / (2*np.pi))).astype(int)
        depth = ranges[k % BEAMS]
        free = dx**2 + dy**2 < np.maximum(depth - .018, 0.)**2
        evidence = self.evidence[sy, sx]
        evidence[free] -= 1
        hit = ranges < RANGE
        a, d = ANGLES[hit] + yaw, ranges[hit] + .015
        # A small step past the hit resolves the side of a grid-aligned wall.
        ix = np.floor((x + d * np.cos(a)) / RES).astype(int)
        iy = np.floor((y + d * np.sin(a)) / RES).astype(int)
        keep = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        # One vote per hit cell per scan, even when multiple rays agree.
        self.evidence[iy[keep], ix[keep]] += 5
        np.clip(evidence, -12, 12, out=evidence)
        self.grid[sy, sx] = np.where(evidence > 0, WALL, evidence < 0)

    def save(self, folder):
        """Binary PGM with north at the top and a ROS map_server YAML."""
        folder = Path(folder)
        h, w = self.grid.shape
        pixels = np.array([205, 254, 0], np.uint8)[self.grid[::-1]]
        (folder / 'map.pgm').write_bytes(f'P5\n{w} {h}\n255\n'.encode() + pixels.tobytes())
        (folder / 'map.yaml').write_text(
            f'image: map.pgm\nmode: trinary\nresolution: {RES}\norigin: [0.0, 0.0, 0.0]\n'
            'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
