"""Frontier planning in observed free space. No scene or simulator imports."""
import math
from collections import deque

import numpy as np

from .mapping import ANGLES, FREE, RANGE, RES, UNKNOWN, WALL

CELL = RES * 2  # Plan on every other cell of the fine map.
CLEAR = 5      # Inflate returns by 50 cm on each side.


def counts(mask, radius):
    """Square window sums via a padded integral image."""
    a = np.pad(mask, ((radius+1, radius), (radius+1, radius)))
    a = a.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    n = 2*radius+1
    return a[n:, n:] - a[:-n, n:] - a[n:, :-n] + a[:-n, :-n]


def field(safe, xy):
    """Breadth-first travel distance and parents, never cut blocked corners."""
    ys, xs = np.nonzero(safe)
    if not len(xs):
        return None, None
    x, y = (xy - RES * .5) / CELL
    k = np.argmin((xs-x)**2 + (ys-y)**2)
    if np.hypot(xs[k]-x, ys[k]-y)*CELL > .32:
        return None, None
    padded = np.pad(safe, 1)
    stride = padded.shape[1]
    s = (ys[k]+1).item()*stride + (xs[k]+1).item()
    unvisited = bytearray(padded.tobytes())
    parent = [-1] * len(unvisited)
    distances = [-1] * len(unvisited)
    queue = deque([s])
    unvisited[s] = 0
    distances[s] = 0
    while queue:
        i = queue.popleft()
        for j in (i+1, i-1, i+stride, i-stride):
            if unvisited[j]:
                unvisited[j] = 0
                parent[j] = i
                distances[j] = distances[i]+1
                queue.append(j)
    dist = np.array(distances, dtype=np.int32).reshape(padded.shape)[1:-1, 1:-1]

    def backtrack(y, x):
        route = []
        j = (int(y)+1)*stride + int(x)+1
        while j != -1:
            row, col = divmod(j, stride)
            route.append((col-1, row-1))
            j = parent[j]
        return np.array(route[::-1]) * CELL + RES * .5
    return dist, backtrack


def clear_segment(a, b, safe):
    n = math.ceil(np.linalg.norm(a-b) / (RES*.45)) + 1
    cells = np.floor(np.linspace(a, b, n) / RES).astype(int)
    return bool(safe[cells[:, 1], cells[:, 0]].all())


def simplify(start, route, safe):
    """Select the furthest line-of-sight waypoint on each path segment."""
    p, path, idx = start, [], 0
    while idx < len(route):
        j = len(route) - 1
        while j > idx and not clear_segment(p, route[j], safe):
            j -= 1
        p = route[j]
        path.append(p)
        idx = j + 1
    return path


# Predict visible unknown area from a candidate using just the current map.
theta = np.arange(96) * (2*np.pi/96)
radii = np.arange(1, round(RANGE/RES))
OFF_X = np.rint(np.cos(theta[:, None]) * radii).astype(int)
OFF_Y = np.rint(np.sin(theta[:, None]) * radii).astype(int)


def expected_gain(grid, y, x):
    values = grid[np.clip(y + OFF_Y, 0, grid.shape[0]-1),
                  np.clip(x + OFF_X, 0, grid.shape[1]-1)]
    visible = np.logical_and.accumulate(values != WALL, axis=1)
    return ((visible & (values == UNKNOWN)) * radii).sum() * 2*np.pi*RES**2 / len(theta)


def steer(pose, target):
    delta = target - pose[:2]
    error = math.atan2(delta[1], delta[0]) - pose[2]
    error = math.atan2(math.sin(error), math.cos(error))
    v = min(.42, 1.3*np.linalg.norm(delta)) * max(0., math.cos(error))**3
    return float(v), float(np.clip(2.1*error, -.65, .65))


class Explorer:
    """All frontier planners share their reachable candidate set, path and follower."""

    def __init__(self, mode, home):
        self.mode, self.home = mode, np.array(home)
        self.path = []
        self.recent = []
        self.goals = 0
        self.returning = self.finished = False
        self.issue = ''
        self.next_check = 0.
        self.last_progress = 0.
        self.previous_xy = None
        self.goal = None
        self.memory = []

    def _routes(self, dist, route):
        """Candidate costs in cell units and the corresponding route lookup."""
        return dist, route

    _simplify = staticmethod(simplify)

    def plan(self, t, pose, grid):
        xy = pose[:2]
        free = grid == FREE
        unknown = grid == UNKNOWN
        safe = free & (counts(grid == WALL, CLEAR) == 0) & (counts(unknown, 3) == 0)
        safe[:CLEAR] = safe[-CLEAR:] = False
        safe[:, :CLEAR] = safe[:, -CLEAR:] = False
        dist, route = field(safe[::2, ::2], xy)
        if dist is None:
            self.issue = 'no_safe_start'
            self.path = []
            return
        costs, route = self._routes(dist, route)
        # Frontier cells are on the free side. Ignore isolated pinholes at
        # obstacle boundaries. Stand back from the edge for body clearance.
        edge = free & (counts(unknown, 1) > 0) & (counts(grid == WALL, 2) == 0)
        candidates = (counts(edge, 6)[::2, ::2] >= 3) & (dist >= 3)
        for goal in self.recent:
            x, y = np.rint((goal-RES*.5)/CELL).astype(int)
            candidates[max(0,y-3):y+4, max(0,x-3):x+4] = False
        ii, jj = np.nonzero(candidates)
        if len(ii):
            steps = costs[ii, jj]
            if self.mode == 'nearest':
                k = steps.argmin()
            else:
                # Evaluate distinct viewpoints, including nearby alternatives.
                ranked = np.argsort(steps, kind='stable')
                unique = {}
                for u in ranked:
                    unique.setdefault((ii[u]//5, jj[u]//5), u)
                def utility(u):
                    i, j = ii[u], jj[u]
                    gain = expected_gain(grid, 2*i, 2*j)
                    dx, dy = np.array([j, i])*CELL + .5*RES - xy
                    turn = 1 - math.cos(math.atan2(dy, dx) - pose[2])
                    travel = steps[u]*CELL
                    if self.mode == 'utility':
                        # GB-L-style utility frontier. Distances in metres.
                        return gain * math.exp(-.2 * travel)
                    # Adding a prior for small frontiers and a superlinear
                    # cost keeps the robot from abandoning nearby blind spots.
                    return (gain+12)/(travel + 1.5 + 1.6*turn)**1.7
                k = max(unique.values(), key=utility)
                # Finish an adjacent pocket before taking a long detour.
                # Near the end, use a short local tour to clear small occlusions.
                close = steps.argmin()
                if self.mode == 'gain' and steps[k]*CELL > 6 and steps[close]*CELL < 3.5:
                    k = close
            i, j = ii[k], jj[k]
            self.returning = False
            self.goals += 1
        else:
            self.returning = True
            ii, jj = np.nonzero(dist >= 0)
            coords = np.column_stack((jj, ii))*CELL + RES*.5
            k = np.argmin(np.linalg.norm(coords-self.home, axis=1))
            if np.linalg.norm(coords[k]-self.home) > .3:
                self.issue = 'no_safe_return'
                self.path = []
                return
            i, j = ii[k], jj[k]
        self.path = self._simplify(xy, route(i, j), safe)
        self.goal = self.path[-1]
        self.last_progress = t
        self.previous_xy = xy.copy()
        self.next_check = t+1.4
        self.memory.append((t, *self.goal, int(self.returning)))

    def command(self, t, pose, grid, ranges):
        if self.returning and np.linalg.norm(self.home-pose[:2]) < .22:
            self.finished = True
            return 0., 0.
        while self.path and np.linalg.norm(self.path[0]-pose[:2]) < .20:
            self.path.pop(0)
        if not self.path and self.goal is not None and not self.returning:
            self.recent.append(self.goal)
        if self.path and t >= self.next_check:
            self.next_check = t + 1.4
            x, y = (self.goal / RES).astype(int)
            patch = grid[max(0, y-9):y+10, max(0, x-9):x+10]
            if not self.returning and (patch == UNKNOWN).sum() < 6:
                self.path = []
            if np.linalg.norm(pose[:2] - self.previous_xy) > .25:
                self.previous_xy = pose[:2].copy()
                self.last_progress = t
            if t-self.last_progress > 20:
                self.issue = 'route_timeout'
                return 0., 0.
        if not self.path:
            self.plan(t, pose, grid)
        if not self.path:
            return 0., 0.
        return steer(pose, self.path[0])


class Reactive:
    """Map-free corridor following: walk ahead, choose an open turn at a blockage."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.goal = None
        self.goals = 0
        self.returning = self.finished = False
        self.issue = ''
        self.memory = []
        self.heading = None

    def command(self, t, pose, grid, ranges):
        if self.heading is None:
            self.heading = pose[2]
        error = self.heading - pose[2]
        front = ranges[(np.cos(ANGLES) > .85)].min()
        if math.cos(error) > .90 and front < .97:
            # Prefer long, wide openings, break ties stochastically.
            beams = np.array([np.roll(ranges, k) for k in range(-42, 43, 4)])
            score = beams.min(0) + .65*np.cos(ANGLES) + self.rng.uniform(0, .45, len(ranges))
            self.heading = pose[2] + ANGLES[score.argmax()]
            self.goals += 1
        self.goal = pose[:2] + 2*np.array([math.cos(self.heading), math.sin(self.heading)])
        v, w = steer(pose, self.goal)
        return v*min(1., max(0., (front-.48)/.42)), w
