"""Incremental maps from 32-channel MuJoCo first returns with ideal pose and labels.

Only static hits enter the map. Group 4 traffic occludes beams and appears in
the latest scan only. Geom groups supply ideal semantics.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import SHAPE, RES

RANGE = 6.
VOXEL = .04
GROUPS = np.array([1, 1, 0, 0, 1, 1], np.uint8)
OFFSET = np.array([.30, 0., .045])
ELEVATIONS = np.array([-63, -52, -44, -38, -31, -27, -24, -21, -19, -17, -15,
                       -13, -11.5, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
                       0, 2, 4, 7, 10, 14, 20, 29, 42])


class Survey:
    def __init__(self, m):
        self.m = m
        self.height = np.full(SHAPE, np.nan, np.float32)
        self.wall = np.zeros(SHAPE, bool)
        self.roof = np.zeros(SHAPE, bool)
        self.traffic = np.zeros(SHAPE, bool)
        self._d2 = np.full(self.height.size, np.inf)
        az, el = np.meshgrid(np.deg2rad(np.arange(360)), np.deg2rad(ELEVATIONS))
        self._rays = np.stack([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)], -1).reshape(-1, 3)
        self._ids = np.empty(len(self._rays), np.int32)
        self._dist = np.empty(len(self._rays))
        self._norm = np.empty_like(self._rays)
        ny, nx = np.ceil(np.array(SHAPE)*RES/VOXEL).astype(int)
        self._voxels = np.zeros((80, ny, nx), bool)
        self._xyz, self._labels = [], []
        self.scans = 0
        self.npoints = 0

    def scan(self, d):
        """Integrate a 360-degree scan at the current free-base pose."""
        R = np.empty(9)
        mj.mju_quat2Mat(R, d.qpos[3:7])
        R = R.reshape(3, 3)
        origin = d.qpos[:3] + R @ OFFSET
        vec = self._rays @ R.T
        mj.mj_multiRay(self.m, d, origin, vec.ravel(), GROUPS, True, -1,
                       self._ids, self._dist, self._norm.ravel(), len(vec), RANGE)
        self.scans += 1
        hit = np.flatnonzero((self._ids >= 0) & (self._dist >= .025) & (self._dist <= RANGE))
        xyz = origin + vec[hit]*self._dist[hit, None]
        normals = self._norm[hit]
        group = self.m.geom_group[self._ids[hit]]
        # Resolve grid-aligned vertical boundaries on the occupied side.
        xy = (xyz[:, :2] - .0005*normals[:, :2])/RES
        x, y = np.floor(xy).astype(np.int32).T
        ok = (x >= 0) & (x < SHAPE[1]) & (y >= 0) & (y < SHAPE[0])
        self.traffic.fill(False)
        for label, layer in ((0, self.wall), (1, self.roof), (4, self.traffic)):
            mask = ok & (group == label)
            layer[y[mask], x[mask]] = True
        # Vertical stair faces belong in the cloud but are not support surfaces.
        # Retain the hit nearest each cell centre to avoid averaging across steps.
        idx = np.flatnonzero(ok & (group == 5) & (normals[:, 2] > .65))
        cells = y[idx]*SHAPE[1] + x[idx]
        d2 = (xy[idx, 0]-x[idx]-.5)**2 + (xy[idx, 1]-y[idx]-.5)**2
        better = d2 < self._d2[cells]
        np.minimum.at(self._d2, cells, d2)
        use = better & (d2 == self._d2[cells])
        self.height.ravel()[cells[use]] = xyz[idx[use], 2]
        static = group != 4
        if static.all():
            self._cloud(xyz, group)
        else:
            self._cloud(xyz[static], group[static])

    def _cloud(self, xyz, group):
        # One actual first-return sample per 4 cm voxel, no synthesized surfaces.
        nz, ny, nx = self._voxels.shape
        x, y, z = np.floor(xyz/VOXEL+1e-7).astype(np.int32).T
        ok = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
        ids = np.flatnonzero(ok)
        key = (z[ids]*ny+y[ids])*nx+x[ids]
        seen = self._voxels.ravel()
        new = ~seen[key]
        if not new.any():
            return
        keys, take = np.unique(key[new], return_index=True)
        seen[keys] = True
        rows = ids[new][take]
        self.npoints += len(rows)
        self._xyz.append(xyz[rows].astype(np.float32))
        self._labels.append(group[rows].astype(np.uint8))

    def points(self):
        """Return world-frame XYZ and hit geom group (0 wall, 1 roof, 5 ground)."""
        if not self._xyz:
            return np.empty((0, 3), np.float32), np.empty(0, np.uint8)
        return np.concatenate(self._xyz), np.concatenate(self._labels)

    def save(self, folder):
        """Save a binary little-endian PLY, capped below 6 MB."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        xyz, group = self.points()
        stride = max(1, (len(group)+369999)//370000)
        xyz, group = xyz[::stride], group[::stride]
        pts = np.empty(len(group), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3), ('group','u1')])
        pts['xyz'], pts['group'] = xyz, group
        t = np.clip(xyz[:, 2:3]/.55, 0., 1.)
        pts['rgb'] = (1-t)*[39, 124, 174] + t*[100, 222, 169]
        pts['rgb'][group == 0] = [112, 126, 144]
        pts['rgb'][group == 1] = [251, 157, 63]
        header = ('ply\nformat binary_little_endian 1.0\n'
                  f'element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n'
                  'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                  'property uchar group\nend_header\n')
        with (folder/'cloud.ply').open('wb') as f:
            f.write(header.encode('ascii'))
            pts.tofile(f)
