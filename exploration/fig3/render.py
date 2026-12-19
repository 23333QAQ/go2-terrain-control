"""Daylight render of the exported ETH ground and overhead meshes on CPU.

Optional dependency: embreex==4.4.0.post1. No Blender, GPU or display required.
For example, python -m exploration.fig3.render --scene DIR --out DIR/views
Use --sheet to scout paired viewpoints before choosing --camera x y z yaw pitch.
All coordinates are metres, with +Z up and angles in degrees from +X.
"""
import argparse
import json
import math
from pathlib import Path

from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_obj(path):
    """Load plain 3-D geometry, deliberately ignoring materials and UVs."""
    vertices, faces = [], []
    with path.open() as source:
        for line in source:
            if line.startswith('v '):
                vertices.append(line.split()[1:4])
            elif line.startswith('f '):
                ids = [int(x.split('/')[0]) for x in line.split()[1:]]
                ids = [i-1 if i > 0 else len(vertices)+i for i in ids]
                faces.extend((ids[0], a, b) for a, b in zip(ids[1:], ids[2:]))
    vertices = np.asarray(vertices, dtype=np.float32)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError(f'Invalid or empty mesh {path}')
    return vertices[np.asarray(faces)]


def box_faces(boxes):
    """Triangulate the actual MuJoCo half-extents and wxyz orientations."""
    signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype='f')
    quads = np.array([[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    indices = quads[:, [[0,1,2],[0,2,3]]].reshape(-1, 3)
    vertices = signs[None, :, :]*boxes[:, None, 3:6]
    if boxes.shape[1] == 10:
        q = unit(boxes[:, None, 6:10])
        twist = 2*np.cross(q[:, :, 1:], vertices)
        vertices += q[:, :, :1]*twist + np.cross(q[:, :, 1:], twist)
    vertices += boxes[:, None, :3]
    return vertices[:, indices].reshape(-1, 3, 3)


def field_faces(origin, z):
    """Positive x/y sample order and SW–NE diagonals as in MuJoCo mj_ray."""
    m, n = z.shape
    u, v = np.meshgrid(np.linspace(-1., 1., n, dtype='f'), np.linspace(-1., 1., m, dtype='f'))
    points = np.stack((u+origin[0], v+origin[1], z), axis=-1)
    a, b = points[:-1,:-1], points[:-1,1:]
    c, d = points[1:,:-1], points[1:,1:]
    surface = np.stack([a,b,d, a,d,c], axis=2).reshape(-1, 3, 3)
    ring = np.concatenate((points[0,:-1], points[:-1,-1], points[-1,:0:-1], points[:0:-1,0]))
    base = ring.copy()
    base[:, 2] = .1
    upper, lower = np.roll(ring, -1, axis=0), np.roll(base, -1, axis=0)
    walls = np.stack([base,lower,upper, base,upper,ring], axis=1).reshape(-1, 3, 3)
    return np.concatenate([surface, walls])


def load_solids(path):
    """Build triangle buffers from the same collision arrays as the simulator."""
    with np.load(path, allow_pickle=False) as data:
        boxes = np.asarray(data['boxes'], dtype='f').reshape(-1, 6)
        roofs = np.asarray(data['roofs'], dtype='f').reshape(-1, 10)
        fields, origins = data['fields'], data['origins'].astype('f')
    # The common 10 cm foundation is split on 2 m module boundaries only
    # so the progressive view can reveal individual cells in solver order.
    x, y = np.meshgrid(np.arange(1, 40, 2), np.arange(1, 40, 2))
    foundation = np.empty((x.size, 6), 'f')
    foundation[:] = [0, 0, .05, 1., 1., .05]
    foundation[:, :2] = np.stack([x, y], axis=-1).reshape(-1, 2)
    blocks = np.concatenate([foundation, boxes])
    meshes = [box_faces(blocks)]
    owners = [np.repeat(blocks[:, :2], 12, axis=0)]
    for origin, field in zip(origins, fields, strict=True):
        mesh = field_faces(origin, field)
        meshes.append(mesh)
        owners.append(np.broadcast_to(origin, (len(mesh), 2)))
    return np.concatenate(meshes), box_faces(roofs), np.concatenate(owners)


def unit(x):
    return x/np.maximum(np.sqrt((x*x).sum(axis=-1, keepdims=True)), 1e-12)


def vec(*xyz):
    return np.asarray(xyz, dtype='f')


def basis(yaw, pitch):
    y, p = np.radians([yaw, pitch])
    forward = vec(np.cos(p)*np.cos(y), np.cos(p)*np.sin(y), np.sin(p))
    right = vec(np.sin(y), -np.cos(y), 0.)
    return forward, right, np.cross(right, forward)


class World:
    """Two-sided white diffuse surfaces. No geometry added by the renderer."""
    def __init__(self, faces):
        self.scene = EmbreeScene()
        self.mesh = TriangleMesh(self.scene, np.ascontiguousarray(faces, dtype='f'))

    def depth(self, origins, rays):
        return self.scene.run(np.ascontiguousarray(origins, dtype='f'),
                              np.ascontiguousarray(rays, dtype='f'), query='DISTANCE')

    def irradiance(self, point, normal, sun, samples, rng):
        """Soft sun, cosine-weighted sky occlusion and a diffuse bounce floor."""
        origins = point + normal*.00014
        up = np.zeros_like(normal)
        up[:, 2] = 1
        up[np.abs(normal[:, 2]) > .96] = (1, 0, 0)
        tangent = unit(np.cross(normal, up))
        bitangent = np.cross(normal, tangent)
        ao = np.zeros((len(point), 1), dtype='f')
        # Stratification in equal projected area controls noise on flats.
        phase = rng.random((len(point), 1), dtype='f')
        shift = rng.random((len(point), 1), dtype='f')
        for k in range(samples):
            r2 = (k+shift)/samples
            theta = (phase + .618033989*k)*(2*math.pi)
            direction = (np.sqrt(1.-r2)*normal + np.sqrt(r2)*(
                np.sin(theta)*tangent + np.cos(theta)*bitangent))
            d = self.depth(origins, direction)
            ao[:, 0] += 1-np.exp(-d*.79)
        ao /= samples
        # One small solar disc, averaged across subpixels and stratified rays.
        direct = np.zeros_like(ao)
        n_sun = max(1, samples//2)
        ux = unit(np.cross(sun, vec(0, 0, 1)))
        uy = np.cross(sun, ux)
        for k in range(n_sun):
            theta = (phase + .618033989*k)*(2*math.pi)
            radius = .034*np.sqrt((k+shift)/n_sun)
            direction = sun + radius*(np.sin(theta)*ux + np.cos(theta)*uy)
            direct[:, 0] += self.depth(origins, direction) > 100
        direct *= np.maximum((normal*sun).sum(axis=1, keepdims=True), 0.)/n_sun
        sky = (.67 + .33*normal[:, 2:3])*vec(.165, .216, .349)
        return ((ao*.87 + .13)*sky + vec(.040, .036, .041)
                + direct*(.85+.15*ao)*vec(.74, .603, .389))

    def render(self, camera, width, height, samples=12, ss=2, fov=53., span=None):
        eye = vec(*camera[:3])
        yaw, pitch = camera[3:]
        forward, right, up = basis(yaw, pitch)
        sun = unit(vec(.04, -.11, .96) + .86*right + .23*forward)
        w, h = width*ss, height*ss
        aperture = 2.*math.tan(math.radians(fov)*.5) if span is None else span
        rng = np.random.default_rng(137)
        result = np.empty((height, width, 3), dtype=np.uint8)
        # Keep memory bounded when processing multi-megapixel stills.
        for row in range(0, height, 64):
            end = min(row+64, height)
            y, x = np.mgrid[row*ss:end*ss, :w].astype('f')
            u = ((x.ravel()+.5-w/2)*(aperture/h))[:, None]
            v = ((h/2-.5-y.ravel())*(aperture/h))[:, None]
            delta = u*right + v*up
            if span is None:
                rays, origins = unit(forward+delta), np.broadcast_to(eye, delta.shape).copy()
                t = np.sqrt(np.clip(rays[:, 2:3]*1.9, 0., 1.))
                color = (1-t)*vec(.836, .924, .968) + t*vec(.362, .652, .939)
            else:
                origins, rays = eye+delta, np.broadcast_to(forward, delta.shape).copy()
                t = ((v/span)+.5)
                color = (1-t)*vec(.42, .497, .593) + t*vec(.62, .71, .806)
            trace = self.scene.run(origins, rays, output=1)
            hit = trace['primID'] >= 0
            if hit.any():
                distance = trace['tfar'][hit, None]
                n = unit(trace['Ng'][hit])
                n[(n*rays[hit]).sum(1) > 0] *= -1
                points = origins[hit]+rays[hit]*distance
                light = self.irradiance(points, n, sun, samples, rng)
                if span is None:
                    haze = 1-np.exp(-.006*np.maximum(0., distance-3))
                    light = (1-haze)*light + haze*vec(.71, .824, .95)
                else:
                    light *= 1.19
                color[hit] = light
            rgb = color.reshape(end-row, ss, width, ss, 3).mean((1, 3))
            result[row:end] = (255*np.clip(rgb, 0, 1)**(1/2.2)+.5).astype('u1')
        return Image.fromarray(result)


def overview(world, faces, w, h, samples, ss, framing=None):
    """Fit a parallel projection to the actual vertex bounds."""
    if framing is None:
        framing = faces
    points = framing.reshape(-1, 3)
    center = (points.max(0)+points.min(0))*.5
    forward, right, up = basis(67., -33.)
    bounds = (points-center) @ np.stack([right, up]).T
    mid = (bounds.max(0)+bounds.min(0))*.5
    if faces is not framing:
        subset = (faces.reshape(-1, 3)-center) @ np.stack([right, up]).T
        mid = (subset.max(0)+subset.min(0))*.5
    eye = center-forward*90 + mid[0]*right + mid[1]*up
    dx, dy = np.ptp(bounds, axis=0)
    span = float(max(dy, dx*h/w)*1.09)
    return world.render((*eye, 67., -33.), w, h, samples, ss, span=span)


def progress(ground, order, owners):
    """Use the recorded chronological order, with row zero at the north."""
    ny, nx = order.shape
    x, y = (ground[:, :, :2].mean(1) if owners is None else owners).T
    i = np.clip((x//2).astype(int), 0, nx-1)
    j = np.clip(ny-1-(y//2).astype(int), 0, ny-1)
    rank = np.argsort(np.argsort(order.ravel(), kind='stable')).reshape(ny, nx)
    ranks = rank[j, i]
    return [ground[ranks < k] for k in (1, 4, 10, 23)]


def scout(worlds, out, offset, fov):
    """Render a contact sheet of candidate viewpoints with and without roofs."""
    rng = np.random.default_rng(offset)
    count = 12
    aims = rng.uniform(5., 35., (count, 2))
    yaw = np.degrees(np.arctan2(20-aims[:, 1], 20-aims[:, 0])) + rng.uniform(-46, 46, count)
    origin = np.column_stack((aims, np.full(count, 10.)))
    floor = 10.-worlds[0].depth(origin, np.tile([0, 0, -1], (count, 1)))
    sheet = Image.new('RGB', (4*408, 6*238), '#f7f7f7')
    draw = ImageDraw.Draw(sheet)
    cameras = []
    for i, xy in enumerate(aims):
        camera = [*xy, max(0., floor[i])+rng.uniform(1.7, 2.75), yaw[i], rng.uniform(-18, -11)]
        cameras.append(list(map(float, camera)))
        x, y = (i%2)*816, (i//2)*238
        for j, world in enumerate(worlds):
            im = world.render(camera, 404, 220, samples=2, ss=1, fov=fov)
            sheet.paste(im, (x+j*408, y))
        draw.text((x, y+221), f'{i:02}   ' + ' '.join(f'{v:.2f}' for v in camera), fill='#152433')
    sheet.save(out/f'sheet-{offset}.jpg', quality=94)
    (out/f'cameras-{offset}.json').write_text(json.dumps(cameras, indent=2)+'\n')


def annotate(stages, pair):
    """Small English captions to match the structure of the paper figure."""
    w, h = stages.size
    label_height = round(w*.034)
    doc = Image.new('RGB', (w, h+pair.height+label_height*2), 'white')
    doc.paste(stages, (0, label_height))
    doc.paste(pair, (0, h+label_height*2))
    draw = ImageDraw.Draw(doc)
    title = ImageFont.load_default(size=round(label_height*.63))
    for y, label in ((0, 'Connect tiles'), (h+label_height, 'Add overhanging obstacles')):
        draw.text((w*.012, y+label_height*.50), label, fill='#192638', font=title, anchor='lm')
    for x, y in [(i*w/4, label_height+.88*h) for i in range(1,4)] + [
        (w/2, h+2*label_height+.88*pair.height)]:
        a = w*.011
        draw.polygon([(x+a*u, y+a*v) for u,v in (
            (-2,-.36), (.4,-.36), (.4,-.86), (1.98,0), (.4,.86), (.4,.36), (-2,.36))],
            fill='#172f6d')
    return doc


def render(scene, out, camera, width, samples, ss, fov, sheet, order):
    out.mkdir(parents=True, exist_ok=True)
    if (scene/'solids.npz').exists():
        ground, roofs, owners = load_solids(scene/'solids.npz')
    else:
        ground, roofs, owners = load_obj(scene/'ground.obj'), load_obj(scene/'overhead.obj'), None
    full = np.concatenate([ground, roofs])
    worlds = [World(ground), World(full)]
    if sheet is not None:
        scout(worlds, out, sheet, fov)
        return
    h = round(width*.56)
    pair = Image.new('RGB', (2*width+4, h), 'white')
    for j, name in enumerate(('ground', 'overhead')):
        frame = worlds[j].render(camera, width, h, samples, ss, fov=fov)
        frame.save(out/f'{name}.png')
        pair.paste(frame, ((width+4)*j, 0))
        print(out/f'{name}.png', flush=True)
    pair.save(out/'pair.png')
    overview(worlds[1], full, width, h, samples, ss).save(out/'overview.png')
    wave = order or scene/'wave_order.npy'
    if wave.exists():
        stages = progress(ground, np.load(wave, allow_pickle=False), owners)
        panels = Image.new('RGB', (pair.width, round(h*.64)), 'white')
        w, ph = width//2+1, panels.height
        for j, mesh in enumerate(stages):
            section = overview(World(mesh), mesh, w, ph, samples, ss, framing=stages[-1])
            panels.paste(section, (w*j, 0))
        panels.save(out/'tiles.png')
        annotate(panels, pair).save(out/'fig3.png')
    params = dict(camera=list(map(float, camera)), fov=fov, width=width, samples=samples,
                  ss=ss, ground_faces=len(ground), overhang_faces=len(full)-len(ground))
    (out/'view.json').write_text(json.dumps(params, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--camera', type=float, nargs=5, default=[24.55, 11.46, 1.925, -12., -18.])
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--samples', type=int, default=12)
    p.add_argument('--ss', type=int, default=2)
    p.add_argument('--fov', type=float, default=50.)
    p.add_argument('--sheet', type=int, help='Make paired camera thumbnails using this seed')
    p.add_argument('--order', type=Path, help='Optional WFC time indices, north-first')
    render(**vars(p.parse_args()))
