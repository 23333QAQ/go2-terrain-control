"""Frontier exploration with a soft terrain cost estimated from observed heights."""
from heapq import heappop, heappush
import math

import numpy as np

from .mapping import FREE, RES
from .planner import CELL, Explorer

RADIUS = 3            # +/- 30 cm from the reference point in both axes
STEP = .06            # 6 cm relief saturates the penalty
WEIGHT = 5.           # 1 m at maximum risk costs as much as 6 m on flat ground


def _relief(z, span=None):
    """Separable min/max over observed samples. Missing neighbours have no vote."""
    def reduce_axis(a, op, axis):
        out = a.copy()
        src, dst = a.swapaxes(0, axis), out.swapaxes(0, axis)
        for d in range(1, RADIUS + 1):
            op(dst[d:], src[:-d], out=dst[d:])
            op(dst[:-d], src[d:], out=dst[:-d])
        return out

    lo = reduce_axis(reduce_axis(z, np.fmin, 0), np.fmin, 1)
    hi = reduce_axis(reduce_axis(z, np.fmax, 0), np.fmax, 1)
    penalty = np.minimum(1., (hi-lo)/STEP)
    if span is not None:
        # A gap may be narrower than one cell. Charge a high soft cost
        # for abrupt changes *inside* a measured cell under the body.
        fine = reduce_axis(reduce_axis(span, np.fmax, 0), np.fmax, 1)
        penalty += 6*np.clip((np.nan_to_num(fine)-.012)/.022, 0., 1.)
    return np.where(np.isfinite(z), penalty, 0.)


def _samples(a, b):
    n = math.ceil(np.linalg.norm(b - a) / (.45 * RES)) + 1
    x, y = np.floor(np.linspace(a, b, n) / RES).astype(int).T
    return y, x


def _weighted_routes(dist, risk):
    """Four-neighbour Dijkstra on exactly the reachable cells of the BFS."""
    # Average risk over the start, middle and end of each 20 cm graph edge.
    # Padding the graph keeps neighbours of the outer boundary inaccessible.
    free = np.pad(dist >= 0, 1)
    h, w = free.shape
    sy, sx = np.argwhere(dist == 0)[0]
    start = int((sy + 1) * w + (sx + 1))
    visited = bytearray((~free).tobytes())
    weight = np.pad(risk, ((2, 2), (2, 2))).ravel().tolist()
    stride = risk.shape[1] + 4
    cost = [math.inf] * (h * w)
    parent = [-1] * (h * w)
    cost[start] = 0.
    queue = [(0., start)]
    neighbors = ((1, 1), (-1, -1), (w, stride), (-w, -stride))
    while queue:
        value, i = heappop(queue)
        if visited[i]:
            continue
        visited[i] = 1
        y, x = divmod(i, w)
        p = 2 * (y * stride + x)
        for delta, offset in neighbors:
            j = i + delta
            if visited[j]:
                continue
            r = (weight[p] + 2 * weight[p + offset] + weight[p + 2 * offset]) / 4
            new = value + 1 + WEIGHT * r
            if new < cost[j]:
                cost[j], parent[j] = new, i
                heappush(queue, (new, j))

    def route(y, x):
        j = (int(y) + 1) * w + int(x) + 1
        path = []
        while j != -1:
            iy, ix = divmod(j, w)
            path.append((ix - 1, iy - 1))
            j = parent[j]
        return np.array(path[::-1]) * CELL + .5 * RES

    return np.array(cost).reshape(h, w)[1:-1, 1:-1], route


class RiskExplorer(Explorer):
    """Keep gain's candidate set, turn penalty, return logic and gait commands.

    Call observe(grid, heights, pose) before each command. Heights are metres
    in the mapper's cell order, with NaN wherever no observation exists.
    risk is a relief cost, not a probability of falling. Unknown
    terrain has no terrain surcharge. The usual occupancy masks still apply.
    """

    def __init__(self, home):
        super().__init__('gain', home)
        self.risk = None
        self._z = None
        self._refresh = False

    def observe(self, grid, heights, pose, span=None):
        if heights.shape != grid.shape:
            raise ValueError('Heights and occupancy map must have equal shapes')
        z = np.where((grid == FREE) & np.isfinite(heights), heights, np.nan).astype(
            np.float32, copy=False)
        # The ground is static. Every observed cell always reveals the
        # same height and span together, so the update mask is shared.
        if span is not None:
            span = np.where(np.isfinite(z), span, np.nan)
        if self._z is None:
            self._z = z
            self.risk = _relief(z, span)
            return
        changed = (z != self._z) & (np.isfinite(z) | np.isfinite(self._z))
        if not changed.any():
            return
        self._z = z
        # Recompute only the affected centres, adding a second halo for the
        # footprint at their boundary. Changes beyond the sensor view are rare.
        def bounds(axis):
            ind = np.flatnonzero(changed.any(axis=axis))
            a, b = max(0, ind[0] - RADIUS), ind[-1] + RADIUS + 1
            lo = max(0, a - RADIUS)
            return slice(a, b), slice(lo, b + RADIUS), slice(a - lo, b - lo)

        y, sy, cy = bounds(1)
        x, sx, cx = bounds(0)
        new = _relief(z[sy, sx], None if span is None else span[sy,sx])[cy, cx]
        raised = new - self.risk[y, x] > .1
        self.risk[y, x] = new
        if self.path and raised.any():
            # A new return along a planned segment can justify a fresh detour.
            a = pose[:2]
            for b in self.path:
                iy, ix = _samples(a, b)
                iy, ix = iy - y.start, ix - x.start
                ok = (iy >= 0) & (ix >= 0) & (iy < raised.shape[0]) & (ix < raised.shape[1])
                if raised[iy[ok], ix[ok]].any():
                    self._refresh = True
                    break
                a = b

    def command(self, t, pose, grid, ranges):
        if self._refresh and self.path and t >= self.next_check:
            self.plan(t, pose, grid)
        return super().command(t, pose, grid, ranges)

    def _routes(self, dist, route):
        self._refresh = False
        if self.risk is None or not self.risk.any():
            return super()._routes(dist, route)
        return _weighted_routes(dist, self.risk)

    def _simplify(self, start, route, safe):
        if self.risk is None or not self.risk.any():
            return super()._simplify(start, route, safe)
        # A line-of-sight shortcut may cut straight across the rubble.
        # Bound both peak risk and integrated exposure by the original subpath.
        nodes = np.vstack([start, route])
        peak, exposure = [], [0.]
        for a, b in zip(nodes, nodes[1:]):
            r = self.risk[_samples(a, b)]
            peak.append(r.max())
            exposure.append(exposure[-1] + np.linalg.norm(b-a) * r.mean())
        path, i = [], 0
        while i < len(route):
            peaks = np.maximum.accumulate(peak[i:])
            j = len(route)
            while j > i + 1:
                cells = _samples(nodes[i], nodes[j])
                if safe[cells].all():
                    r = self.risk[cells]
                    length = np.linalg.norm(nodes[j] - nodes[i])
                    if (r.max() <= peaks[j-i-1] + 1e-6 and
                            length * r.mean() <= exposure[j] - exposure[i] + 1e-6):
                        break
                j -= 1
            path.append(nodes[j])
            i = j
        return path
