"""A damaged 40 m × 30 m floor in MuJoCo, with optional uneven walking surfaces.

Group 0 contains the solid, scan-visible structures. Group 1 is the floor.
Groups 2/3 are the original Go2 visuals/collisions. To display group 4 (purely
decorative debris) and group 5 (collidable uneven terrain), set
scene_option.geomgroup[4:6] = 1 when rendering.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


WIDTH, HEIGHT = 40.0, 30.0
START = (2.0, 2.0)
MODEL = Path(__file__).resolve().parents[1] / 'unitree_go2'


def _structures(seed):
    """Thirteen rooms and a circulation loop. All bounds are on a 10 cm grid."""
    rng = np.random.default_rng(seed)
    yield 'outer', (0., 0., .3, HEIGHT)
    yield 'outer', (39.7, 0., WIDTH, HEIGHT)
    yield 'outer', (.3, 0., 39.7, .3)
    yield 'outer', (.3, 29.7, 39.7, HEIGHT)

    def partition(x0, y0, x1, y1, *doors):
        # Door coordinates run along the long axis. Round breaches to the
        # laser-map grid. At full jitter each is still at least 2.4 m wide.
        horizontal = x1 - x0 > y1 - y0
        start, stop = (x0, x1) if horizontal else (y0, y1)

        def bounds(a, b):
            return (a, y0, b, y1) if horizontal else (x0, a, x1, b)

        for nominal in doors:
            centre = nominal + int(rng.integers(-3, 4)) / 10
            radius = int(rng.integers(12, 15)) / 10
            yield 'wall', bounds(start, round(centre - radius, 1))
            start = round(centre + radius, 1)
        yield 'wall', bounds(start, stop)

    # South wing. Two of the five rooms have only a side entrance. A hook
    # of damaged partition forces a detour to see the back of the third room.
    yield from partition(.3, 7.6, 39.7, 8., 4.1, 11.4, 28.7)
    yield from partition(7.4, .3, 7.8, 7.6, 3.6)
    yield from partition(16.4, .3, 16.8, 7.6, 4.9)
    yield from partition(25.6, .3, 26., 7.6)
    yield from partition(32.2, .3, 32.6, 7.6, 3.2)
    yield 'pier', (4.1, 3.4, 5.1, 4.4)
    yield 'wall', (11.5, .3, 11.9, 4.1)
    yield 'rubble', (11.9, .3, 13.5, 2.1)
    yield 'wall', (20., .3, 20.4, 4.8)
    yield 'wall', (20.4, 4.4, 23.2, 4.8)
    yield 'rubble', (26., .3, 27.5, 2.7)
    yield 'rubble', (37.1, .3, 39.7, 2.)
    yield 'wall', (35.6, 4., 36., 7.6)

    # The east–west halls at y=8–10.8 and 19.2–22 are linked by two open
    # north–south passages. Doors in the central blocks add shorter loops.
    yield from partition(.3, 10.8, 8., 11.2)
    yield from partition(.3, 18.8, 8., 19.2, 4.3)
    yield from partition(7.6, 11.2, 8., 18.8, 14.)
    yield 'rubble', (.3, 11.2, 3.3, 13.2)
    yield 'rubble', (.3, 13.2, 1.7, 16.1)
    yield from partition(11., 10.8, 27.6, 11.2, 14.4)
    yield from partition(11., 18.8, 27.6, 19.2, 23.8)
    yield from partition(11., 11.2, 11.4, 18.8)
    yield from partition(19.2, 11.2, 19.6, 18.8, 15.1)
    yield from partition(27.2, 11.2, 27.6, 18.8, 14.2)
    yield 'rubble', (11.4, 16.7, 14.7, 18.8)
    yield 'pier', (15.2, 13.8, 16.3, 14.9)
    yield 'wall', (22.5, 14.8, 24.6, 15.2)
    yield 'rubble', (19.6, 17.2, 21.5, 18.8)
    yield from partition(30.4, 10.8, 39.7, 11.2, 36.4)
    yield from partition(30.4, 18.8, 39.7, 19.2, 33.3)
    yield from partition(30.4, 11.2, 30.8, 18.8)
    yield 'wall', (30.8, 14.0, 34.5, 14.4)
    yield 'wall', (36.9, 15.5, 39.7, 15.9)
    yield 'rubble', (37.9, 15.9, 39.7, 18.8)

    # North wing. The western bay has a single entrance and a blind pocket.
    # The loading hall to its east has paired piers and two exits. The last
    # two bays share a breach offset from the central hall.
    yield from partition(.3, 22., 39.7, 22.4, 3.5, 18., 25.8, 36.8)
    yield from partition(8.5, 22.4, 8.9, 29.7)
    yield from partition(20.6, 22.4, 21., 29.7, 25.3)
    yield from partition(30., 22.4, 30.4, 29.7, 26.1)
    yield 'wall', (4.7, 25.2, 5.1, 29.7)
    yield 'rubble', (.3, 27.5, 2.1, 29.7)
    yield 'pier', (11.5, 25.6, 12.6, 26.7)
    yield 'pier', (15.4, 25.6, 16.5, 26.7)
    yield 'rubble', (18.9, 28., 20.6, 29.7)
    yield 'wall', (25.1, 25.5, 25.5, 29.7)
    yield 'wall', (23.3, 25.1, 27.3, 25.5)
    yield 'rubble', (30.4, 22.4, 33.8, 24.)
    yield 'rubble', (37.1, 27.5, 39.7, 29.7)
    yield 'rubble', (35.4, 28.5, 37.1, 29.7)


def obstacles(seed=42):
    """Ground-truth solid AABBs (xmin, ymin, xmax, ymax) for scoring only."""
    return [bounds for _, bounds in _structures(seed)]


def _vec(*args):
    return ' '.join(f'{v:.8g}' for v in args)


def _decorate(world, rng, kind, bounds, height):
    """Keep broken masonry and exposed steel within the solid's footprint."""
    x0, y0, x1, y1 = bounds
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    w, d = x1 - x0, y1 - y0
    stone = ['.57 .54 .49', '.43 .42 .40', '.67 .63 .54', '.51 .49 .46']
    brick = ['.53 .29 .19', '.65 .36 .23', '.57 .36 .27', '.70 .46 .31']

    def fragment(px, py, z, sizes, color, angles=(0., 0., 0.)):
        ET.SubElement(world, 'geom', type='box', group='4', contype='0',
                      conaffinity='0', pos=_vec(px, py, z), size=_vec(*sizes),
                      rgba=color + ' 1', euler=_vec(*angles))

    if kind == 'rubble':
        # The plinth is solid. Broken fragments above it are visual detail.
        # A tilted slab and fallen beam distinguish the pile from masonry.
        fragment(x, y, height + .16, (.31 * w, .34 * d, .09),
                 stone[2], (.14, -.09, .19))
        fragment(x, y, height + .30, (.39 * w, .10, .095),
                 stone[1], (.04, .21, -.24))
        for _ in range(14):
            radius = rng.uniform(.14, .29)
            px, py = rng.uniform([x0 + radius, y0 + radius], [x1 - radius, y1 - radius])
            on_slab = abs(px - x) < .20 * w and abs(py - y) < .20 * d
            z = height + .33 * radius + (.14 if on_slab else 0.)
            fragment(px, py, z, (.76 * radius, .43 * radius, .42 * radius),
                     rng.choice(stone + brick), rng.uniform(-.6, .6, 3))
    elif kind == 'pier':
        fragment(x, y, height + .065, (.42 * w, .42 * d, .065), stone[1])
        for sx in (-1, 1):
            for sy in (-1, 1):
                h = rng.uniform(.14, .25)
                fragment(x + sx * .29, y + sy * .29, height + h,
                         (.016, .016, h), '.26 .15 .10', (sx * .15, sy * .16, 0.))
    else:
        along_x = w > d
        n = max(1, int(max(w, d) / (1.15 if kind == 'outer' else .68)))
        span = max(w, d) / n
        palette = brick if kind == 'wall' and rng.random() < .55 else stone
        for i in range(n):
            px = x0 + (i + .5) * span if along_x else x
            py = y if along_x else y0 + (i + .5) * span
            a, b = (.485 * span, .45 * d) if along_x else (.45 * w, .485 * span)
            for row in range(int(rng.integers(1, 3))):
                fragment(px, py, height + .065 + row * .134, (a, b, .065),
                         rng.choice(palette))


def model_root(visual):
    """Shared Go2 physics, initial pose and rendering defaults."""
    root = ET.parse(MODEL / 'go2.xml').getroot()
    root.find('compiler').set('meshdir', str(MODEL / 'assets'))
    root.find('option').attrib.update(timestep='.0025', iterations='12', ls_iterations='5')
    root.find(".//default[@class='foot']/geom").attrib.update(
        solref='.008 1', solimp='.90 .95 .001')
    world = root.find('worldbody')
    world.find("body[@name='base']").set('pos', _vec(*START, .445))
    key = root.find("keyframe/key[@name='home']")
    key.set('qpos', _vec(*START) + ' ' + ' '.join(key.get('qpos').split()[2:]))
    floor = ET.SubElement(world, 'geom', name='floor', type='plane', group='1',
                          pos=_vec(WIDTH / 2, HEIGHT / 2, 0.), size=_vec(WIDTH / 2, HEIGHT / 2, .1))
    if not visual:
        for parent in root.iter():
            for child in list(parent):
                if child.tag == 'mesh' or (child.tag == 'geom' and 'mesh' in child.attrib):
                    parent.remove(child)
    else:
        ET.SubElement(root, 'statistic', center=_vec(WIDTH / 2, HEIGHT / 2, 0.), extent=str(WIDTH))
        vis = ET.SubElement(root, 'visual')
        ET.SubElement(vis, 'global', offwidth='1280', offheight='720', fovy='40')
        ET.SubElement(vis, 'quality', shadowsize='2048', offsamples='2')
        ET.SubElement(vis, 'map', znear='.001', zfar='5')
        ET.SubElement(vis, 'headlight', ambient='.33 .35 .39', diffuse='.35 .35 .35',
                      specular='.10 .10 .10')
        ET.SubElement(world, 'light', pos='20 15 8', dir='.37 .55 -1', directional='true',
                      diffuse='.72 .69 .62', specular='.11 .11 .10')
        asset = root.find('asset')
        ET.SubElement(asset, 'texture', name='concrete', type='2d', builtin='checker',
                      width='128', height='128', rgb1='.59 .60 .58', rgb2='.63 .64 .62')
        ET.SubElement(asset, 'material', name='slab', texture='concrete',
                      texrepeat='1 1', texuniform='true', specular='.05')
        floor.set('material', 'slab')

    return root


def build(seed=42, visual=False, rough=False, xml=False):
    """Build identical physics for simulation and replay, with optional art.

    rough controls relief height from 0 (flat) to 1 (up to 7 cm).
    """
    root = model_root(visual)
    world = root.find('worldbody')
    # Independent random streams keep all collision heights identical in replay.
    height_rng, art_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    styles = {'outer': (.85, '.48 .51 .50'), 'wall': (1.10, '.62 .58 .52'),
              'rubble': (.67, '.50 .43 .38'), 'pier': (1.30, '.43 .49 .49')}
    for i, (kind, bounds) in enumerate(_structures(seed)):
        x0, y0, x1, y1 = bounds
        low, color = styles[kind]
        height = low + height_rng.uniform(0., .25)
        ET.SubElement(world, 'geom', name=f'{kind}_{i:02d}', type='box', group='0',
                      pos=_vec((x0 + x1) / 2, (y0 + y1) / 2, height / 2),
                      size=_vec((x1 - x0) / 2, (y1 - y0) / 2, height / 2),
                      rgba=color + ' 1')
        if visual:
            _decorate(world, art_rng, kind, bounds, height)
    if rough:
        from .rubble import add_surface
        add_surface(world, seed, float(rough), obstacles(seed), START)
    if xml:
        return root
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
