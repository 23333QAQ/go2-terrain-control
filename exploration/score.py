"""Offline evaluation only. The mapper and planner must not use the boxes."""

from collections import deque

import numpy as np


def _component(mask, start):
    """Four-connected flood fill. The padded border prevents wraparound."""
    y, x = start
    if not mask[y, x]:
        raise ValueError("Start cell has insufficient ground-truth clearance")
    remaining = np.pad(mask, 1)
    queue = deque([(y + 1, x + 1)])
    remaining[y + 1, x + 1] = False
    while queue:
        i, j = queue.popleft()
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if remaining[a, b]:
                remaining[a, b] = False
                queue.append((a, b))
    return mask & ~remaining[1:-1, 1:-1]


def _neighbors(mask, diagonal=False):
    """Cells next to a true cell, including the cell itself."""
    h, w = mask.shape
    padded = np.pad(mask, 1)
    out = mask.copy()
    for i in range(3):
        for j in range(3):
            if diagonal or i == 1 or j == 1:
                out |= padded[i:i + h, j:j + w]
    return out


def _geometry(shape, boxes, start, resolution, radius):
    """Rasterize occupied cells and find the disk's connected free space."""
    if not np.isfinite([resolution, radius]).all() or resolution <= 0 or radius < 0:
        raise ValueError("Expected positive resolution and nonnegative radius")
    h, w = shape
    sx, sy = start
    if not (0 <= sx < w * resolution and 0 <= sy < h * resolution):
        raise ValueError("Start must lie inside the map")
    origin = (int(sy / resolution), int(sx / resolution))
    x = (np.arange(w) + .5) * resolution
    y = (np.arange(h)[:, None] + .5) * resolution
    wall = np.zeros(shape, dtype=bool)
    clearance = (np.minimum(x, w * resolution - x) >= radius) & (
        np.minimum(y, h * resolution - y) >= radius)
    for xmin, ymin, xmax, ymax in boxes:
        if not (xmin < xmax and ymin < ymax):
            raise ValueError("Invalid obstacle bounds")
        # Distance to the continuous box, so rounded corners are respected.
        dx = np.maximum(0, np.maximum(xmin - x, x - xmax))
        dy = np.maximum(0, np.maximum(ymin - y, y - ymax))
        d2 = dx**2 + dy**2
        wall |= d2 <= 1e-20
        clearance &= d2 > radius**2

    reachable = _component(clearance & ~wall, origin)
    return wall, origin, reachable


def reachable_mask(shape, boxes, start=(2., 2.), resolution=.1, radius=.46):
    """Boolean mask of reachable cell centres for offline scoring.

    Shape is (rows, columns), start is (x, y) in metres. The disk must clear
    the map edges and all obstacle boxes. Connectivity uses four neighbours.
    """
    _, _, reachable = _geometry(shape, boxes, start, resolution, radius)
    return reachable


def evaluate(grid, boxes, start=(2., 2.), resolution=.1, radius=.46):
    """Compare a finished occupancy grid against independent world geometry.

    grid[iy, ix] has its origin at the lower left, with values 0 unknown,
    1 free and 2 occupied. Coordinates in start and (xmin, ymin, xmax, ymax)
    boxes are in metres. All reported fractions are in [0, 1]. If there is
    no supporting evidence for a ratio, it is reported as zero.

    observed_fraction counts all known cells over the entire grid, including
    hidden space. reachable_coverage is the correctly free fraction of the
    ground-truth region reachable by a disk of the given radius. It measures
    mapping coverage, not the fraction physically walked on.

    known_accuracy uses only known cells. unsafe_free_fraction is the fraction
    of predicted free cells whose centres lie in actual obstacles. It does
    not count the clearance buffer as an obstacle.

    Boundary scores compare occupied predictions to wall surface cells next
    to point-free space connected to the start. This proxy excludes obstacle
    interiors and sealed rooms, but does not model sensor range or pose.
    A match allows one cell on each axis, up to sqrt(2) cells in distance.
    """
    grid = np.asarray(grid)
    if grid.ndim != 2 or not np.isin(grid, (0, 1, 2)).all():
        raise ValueError("Expected a 2-D grid with values 0, 1, 2")
    wall, origin, reachable = _geometry(grid.shape, boxes, start, resolution, radius)
    surface = wall & _neighbors(_component(~wall, origin))
    known, free, occupied = grid != 0, grid == 1, grid == 2
    correct = (free & ~wall) | (occupied & wall)
    n_known, n_free, n_occupied = map(int, (known.sum(), free.sum(), occupied.sum()))
    n_surface, n_reachable = int(surface.sum()), int(reachable.sum())
    n_covered = int((free & reachable).sum())
    n_unsafe = int((free & wall).sum())
    precision = int((occupied & _neighbors(surface, True)).sum()) / max(1, n_occupied)
    recall = int((surface & _neighbors(occupied, True)).sum()) / max(1, n_surface)
    return {
        "observed_fraction": n_known / grid.size,
        "all_free_coverage": (n_free - n_unsafe) / max(1, int((~wall).sum())),
        "reachable_coverage": n_covered / n_reachable,
        "known_accuracy": int(correct.sum()) / max(1, n_known),
        "unsafe_free_fraction": n_unsafe / max(1, n_free),
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
        "known_cells": n_known,
        "reachable_cells": n_reachable,
        "covered_cells": n_covered,
        "free_cells": n_free,
        "unsafe_free_cells": n_unsafe,
        "occupied_cells": n_occupied,
        "surface_cells": n_surface,
    }
