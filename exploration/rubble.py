"""Static, walkable low-relief debris for the exploration floor."""
import math
import xml.etree.ElementTree as ET

import numpy as np


COLORS = {
    'brick': ('.54 .36 .25', '.65 .46 .35', '.57 .47 .38', '.70 .51 .39'),
    'slab': ('.51 .50 .46', '.56 .53 .47', '.47 .47 .43', '.64 .61 .53'),
    'beam': ('.45 .40 .30', '.54 .43 .31'),
    'ramp': ('.58 .56 .52', '.61 .59 .56'),
}


def _tile(rng, x, y, kind):
    """Top-face bounds and low/high ends in metres in a 1.6 × 1.5 m patch."""
    swap = bool(rng.integers(2))
    w, d = (1.5, 1.6) if swap else (1.6, 1.5)

    def piece(u0, v0, u1, v1, a, b):
        if swap:
            return (x + v0, y + u0, x + v1, y + u1), a, b, True
        return (x + u0, y + v0, x + u1, y + v1), a, b, False

    if kind == 'ramp':
        h = rng.uniform(.048, .070)
        yield piece(.04, .04, w/2, d-.04, .001, h)
        yield piece(w/2, .04, w-.04, d-.04, h, .001)
    elif kind == 'beam':
        for i in range(3):
            u = (i + .5) * w/3 + rng.uniform(-.05, .05)
            half = rng.uniform(.070, .105)
            h = rng.uniform(.035, .070)
            yield piece(u-half, .04, u+half, d-.04, h, h)
    else:
        n = 4 if kind == 'brick' else 2
        # Irregular staggered joints and a few missing pieces expose the floor.
        for j in range(n):
            edges = np.linspace(0., w, n+1)
            edges[1:-1] += rng.uniform(-.07, .07, n-1)
            for i in range(n):
                if rng.random() < .08:
                    continue
                gap = rng.uniform(.011, .026)
                h = rng.uniform(.018, .059)
                tilt = rng.uniform(-.011, .011) if kind == 'slab' else 0.
                yield piece(edges[i]+gap, j*d/n+gap, edges[i+1]-gap,
                            (j+1)*d/n-gap, h-tilt, h+tilt)


def _box(world, name, bounds, low, high, along_y, color):
    """Place a pitched solid using the two end heights of its top surface."""
    x0, y0, x1, y1 = bounds
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    w, d = x1 - x0, y1 - y0
    rise = high - low
    angle = math.atan2(rise, d if along_y else w)
    half = .042  # The entire bottom face stays below the floor.
    shift = half * math.sin(angle)
    if along_y:
        y += shift
        d = math.hypot(d, rise)
        euler = (angle, 0., 0.)
    else:
        x += shift
        w = math.hypot(w, rise)
        euler = (0., -angle, 0.)
    z = (low + high) / 2 - half * math.cos(angle)

    def vec(*values):
        return ' '.join(f'{v:.10g}' for v in values)

    ET.SubElement(world, 'geom', name=name, type='box', group='5',
                  pos=vec(x, y, z), size=vec(w/2, d/2, half),
                  euler=vec(*euler), rgba=color + ' 1')


def add_surface(world, seed, scale, structures, start):
    """Rank patches by correlated noise, stopping at ~310 m² of top faces."""
    if not 0 < scale <= 1:
        raise ValueError('rough must be between 0 and 1')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 5731]))
    walls = np.asarray(structures)
    noise = rng.normal(size=(20, 25))
    scores = noise.copy()
    # Correlating adjacent patches leaves open detours as well as rough zones.
    for axis in (0, 1):
        for offset in (-1, 1):
            scores += .42 * np.roll(noise, offset, axis=axis)
    area = 0.
    n = 0
    for cell in np.argsort(-scores.ravel()):
        j, i = divmod(int(cell), 25)
        kind = rng.choice(['brick', 'slab', 'beam', 'ramp'], p=[.27, .40, .15, .18])
        for bounds, a, b, along_y in _tile(rng, i*1.6, j*1.5, kind):
            x0, y0, x1, y1 = bounds
            if np.any((walls[:, 0] < x1+.01) & (walls[:, 2] > x0-.01) &
                      (walls[:, 1] < y1+.01) & (walls[:, 3] > y0-.01)):
                continue
            dx = max(0., x0-start[0], start[0]-x1)
            dy = max(0., y0-start[1], start[1]-y1)
            if dx*dx + dy*dy < 1.12**2:
                continue
            _box(world, f'{kind}_{n:04d}', bounds, a*scale, b*scale, along_y,
                 rng.choice(COLORS[kind]))
            n += 1
            area += (x1-x0)*(y1-y0)
        if area >= 310.:
            break
