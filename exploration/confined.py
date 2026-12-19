"""MuJoCo version of the WFC terrain + overhanging boxes in Miki et al., Fig. 3.

Dimensions are in metres. Static box decomposition keeps the space under
roofs concave, unlike colliding with the convex hull of one imported OBJ.
"""
import itertools
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .eth_wfc import WFCCore
from .world import WIDTH, HEIGHT, START, model_root, _vec

TILE, RISE = 2, .096
CORNERS = np.array(list(itertools.product([0, 1], repeat=4))).reshape(-1, 2, 2)
# Abutments, isolated platforms and partitions. Multiple exits per sector.
BLOCKS = [
    (0, 0, .3, 30), (39.7, 0, 40, 30), (.3, 0, 39.7, .3), (.3, 29.7, 39.7, 30),
    (5, 3.9, 6.6, 7), (.3, 6, 2, 7), (8.8, 6, 12, 7), (11, 3, 12, 6),
    (14, .3, 15, 3.5), (15, 2.5, 20, 3.5), (17, 6, 19, 10),
    (22, .3, 24, 2), (22, 5, 24, 8), (24, 6, 28, 8), (27, 3, 28, 6),
    (32, .3, 33.4, 6), (35.8, 4, 39.7, 5.5), (31, 8, 36, 9.5),
    (.3, 12, 4, 13.4), (3, 13.4, 4, 17), (7, 10, 9, 13.4),
    (7, 13.4, 12, 14.4), (11, 10, 12, 13.4), (14.6, 12, 16.6, 16),
    (16.6, 14, 19, 16), (22, 12, 24.4, 16), (24.4, 12, 29.5, 13.6),
    (28, 16, 29.5, 19), (32, 13, 34, 18), (37, 11, 39.7, 13),
    (.3, 20, 6, 21.6), (8.8, 20, 15, 21.6), (13, 17.8, 15, 20),
    (18, 19.2, 20, 24), (20, 20, 24, 21.6), (23, 21.6, 24, 26),
    (27, 22, 30, 24), (32, 21, 34, 24), (34, 21, 39.7, 22),
    (4, 25, 6, 29.7), (9, 24.5, 11, 27), (14, 26, 18, 27.5),
    (28, 27, 30, 29.7), (34, 25, 37, 27),
]

# Bounds of each lower face, underside heights at the two ends and slope axis.
# Low gates are anchored to level pads. Other roofs span ramps and stairs.
ROOFS = [
    (4.6, .3, 6.6, 3.9, .329, .329, 'y'),
    (2, 5.8, 5, 7.2, .35, .91, 'x'),
    (12, 5.5, 17, 7, .65, .42, 'x'),
    (22, 2, 24, 5, .245, .245, 'y'),
    (28, 3, 32, 5.4, .32, .89, 'x'),
    (33.4, 3.8, 35.8, 6, .33, .33, 'x'),
    (4, 12, 7, 13.4, .72, .29, 'x'),
    (12, 12, 14.6, 14.4, .33, .33, 'y'),
    (19, 13, 22, 16, .25, .25, 'y'),
    (29.5, 16, 32, 19, .91, .52, 'x'),
    (34, 12, 37, 13.4, .5, .32, 'x'),
    (6, 19.8, 8.8, 22, .33, .33, 'x'),
    (15, 19, 18, 21.6, .23, .63, 'x'),
    (24, 21.8, 27, 24, .33, .33, 'y'),
    (30, 21, 32, 24, .57, .81, 'y'),
    (11, 25, 14, 27, .235, .235, 'x'),
    (30, 25, 34, 27, .88, .38, 'x'),
]


def roofs(seed):
    # Five pre-defined entrance conditions. Besides varying the ground, let
    # the two planners without overhead sensing start in the open in 4/5 runs.
    for n, (x0, y0, x1, y1, a, b, axis) in enumerate(ROOFS):
        if n == 0:
            a = b = (.329, .46, .54, .62, .70)[(seed-301) % 5]
        yield x0, y0, x1, y1, a, b, axis


def fixed_pads():
    pads = {(0, 0), (1, 0), (0, 1), (1, 1)}
    for x0, y0, x1, y1, a, b, _ in ROOFS:
        if a == b:
            for j in range(max(0, int((y0-.5)//TILE)), math.ceil((y1+.5)/TILE)):
                for i in range(max(0, int((x0-.5)//TILE)), math.ceil((x1+.5)/TILE)):
                    pads.add((j, i))
    return pads


def layout(seed):
    # Match both endpoint heights across each shared edge. Matching the one
    # common corner of diagonal neighbours prevents contradictions at joins.
    connections = []
    weights = []
    for tile in CORNERS:
        neighbours = {}
        for dy, dx in itertools.product(range(-1, 2), repeat=2):
            if not (dy or dx):
                continue
            y, x = np.indices((2, 2))
            match = (y-dy >= 0) & (y-dy < 2) & (x-dx >= 0) & (x-dx < 2)
            y, x = y[match], x[match]
            ok = (CORNERS[:, y-dy, x-dx] == tile[y, x]).all(axis=1)
            neighbours[dy, dx] = np.flatnonzero(ok)
        connections.append(neighbours)
        weights.append(2.2 if tile.sum() in (0, 4) else .9)
    solver = WFCCore(connections, (int(HEIGHT/TILE), int(WIDTH/TILE)), weights, seed)
    for index in sorted(fixed_pads()):
        solver.init(index, 0)
    return CORNERS[solver.solve()]


def _plate(body, name, bounds, low, high, axis, color, roof=False):
    """Box whose upper (ground) or lower (ceiling) face spans given endpoints."""
    x0, y0, x1, y1 = bounds
    x, y = (x0+x1)/2, (y0+y1)/2
    w, h = x1-x0, y1-y0
    rise = high-low
    angle = math.atan2(rise, h if axis == 'y' else w)
    dz = .117 if roof else -.061
    z = (low+high)/2 + dz*math.cos(angle)
    shift = dz*math.sin(angle)
    if axis == 'y':
        y -= shift
        h = math.hypot(h, rise)
        rot = (angle, 0, 0)
    else:
        x -= shift
        w = math.hypot(w, rise)
        rot = (0, -angle, 0)
    ET.SubElement(body, 'geom', name=name, type='box', group='1' if roof else '5',
                  pos=_vec(x, y, z), size=_vec(w/2, h/2, abs(dz)),
                  euler=_vec(*rot), rgba=color + ' 1')


def _ground(body, seed):
    rng = np.random.default_rng([seed, 356])
    wave, pads = layout(seed), fixed_pads()
    for j, i in np.ndindex(wave.shape[:2]):
        x, y, a = TILE*i, TILE*j, wave[j, i]*RISE
        name = f'tile_{j:02d}_{i:02d}'
        bounds = (x, y, x+TILE, y+TILE)
        if not np.ptp(a):
            z = a[0, 0]
            if (j, i) not in pads and rng.random() < .45:
                # A patch of individual, collidable pavement fragments.
                for iy, ix in np.ndindex(3, 3):
                    size = TILE/3
                    u, v = x + ix*size, y + iy*size
                    level = z + rng.uniform(.002, .024)
                    _plate(body, f'chips_{name}_{iy}_{ix}', (u,v,u+size,v+size),
                           level, level, 'x', rng.choice(['.64 .65 .62', '.72 .71 .67', '.60 .62 .60']))
            elif z:
                _plate(body, name, bounds, z, z, 'x', '.72 .73 .70')
            continue
        if np.array_equal(a[:, 0], a[:, 1]) or np.array_equal(a[0], a[1]):
            axis = 'x' if np.array_equal(a[0], a[1]) else 'y'
            lo, hi = a[0, 0], a[1, 1]
            if rng.random() < .53:
                _plate(body, 'ramp_'+name, bounds, lo, hi, axis, '.61 .66 .67')
            else:
                for k in range(5):
                    z = lo + (hi-lo)*(k+.5)/5
                    u = k*TILE/5
                    b = (x+u,y,x+u+.4,y+2) if axis == 'x' else (x,y+u,x+2,y+u+.4)
                    _plate(body, f'stair_{name}_{k}', b, z, z, axis,
                           '.71 .72 .68' if k%2 else '.61 .63 .61')
            continue
        # A twisted tile cannot be one box. Piecewise linear strips bound
        # the transverse seam to 16 mm even at the steepest corner.
        for k in range(6):
            t = (k+.5)/6
            lo, hi = (1-t)*a[0]+t*a[1]
            _plate(body, f'fan_{name}_{k}', (x,y+k/3,x+2,y+(k+1)/3),
                   lo, hi, 'x', '.63 .66 .65' if k%2 else '.66 .69 .68')


def build(seed=301, visual=False, xml=False):
    root = model_root(visual)
    body = root.find('worldbody')
    _ground(body, seed)
    rng = np.random.default_rng([seed, 15])
    for n, (x0, y0, x1, y1) in enumerate(BLOCKS):
        z = .84 if n < 4 else rng.choice([.8, 1., 1.25, 1.6])
        color = rng.choice(['.39 .47 .49', '.46 .52 .53', '.52 .57 .57', '.33 .40 .44'])
        ET.SubElement(body, 'geom', type='box', group='0', name=f'block_{n:02d}',
                      pos=_vec((x0+x1)/2, (y0+y1)/2, z/2),
                      size=_vec((x1-x0)/2, (y1-y0)/2, z/2), rgba=color+' 1')
    for n, (x0, y0, x1, y1, a, b, axis) in enumerate(roofs(seed)):
        _plate(body, f'roof_{n:02d}', (x0, y0, x1, y1), a, b, axis, '.92 .51 .17', True)
    if xml:
        return root
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def export(path, seed=301):
    """Export a viewer-friendly MJCF with relative references to the Go2 assets."""
    import os
    from pathlib import Path
    from .policy import target
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = build(seed, visual=True, xml=True)
    compiler = root.find('compiler')
    compiler.set('meshdir', os.path.relpath(compiler.get('meshdir'), path.parent))
    # Stock MuJoCo viewers hide groups 3–5 by default. Only this display
    # export puts the tile surfaces in the visible floor group.
    for geom in root.findall("worldbody/geom[@group='5']"):
        geom.set('group', '1')
    key = root.find("keyframe/key[@name='home']")
    key.set('qpos', _vec(*START, .307, 1, 0, 0, 0, *target(0., 0., 0.)))
    root.find("worldbody/body[@name='base']").set('pos', _vec(*START, .307))
    root.find('visual/global').attrib.update(azimuth='64', elevation='-37')
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    mj.MjModel.from_xml_path(str(path))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=301)
    parser.add_argument('--out', default='runs/yaoqi/confined/scene.xml')
    args = parser.parse_args()
    export(args.out, args.seed)
