"""Generate ETH OverhangingTerrainPattern meshes. See README for the pinned upstream."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import copy
import gc
import io
import json
from pathlib import Path
import random

import numpy as np
import trimesh
from configs.overhanging_cfg import OverhangingPattern, OverhangingTerrainPattern
from terrain_generator.trimesh_tiles.mesh_parts.create_tiles import get_mesh_gen
from terrain_generator.trimesh_tiles.mesh_parts.overhanging_parts import get_cfg_gen
from terrain_generator.wfc.wfc import WFCSolver
from terrain_generator.wfc.tiles import MeshTile

PIN = '7be9d9a6ebbed7dc669486426184a4694bfd0bb6'
N = 20


def library():
    # The example normally uses Ray and caches mesh files via Blender.
    # Keep the individual source solids instead, so stair voids survive MJCF.
    if not hasattr(trimesh.Trimesh, 'simplify_quadratic_decimation'):
        trimesh.Trimesh.simplify_quadratic_decimation = (
            lambda m, n: m.simplify_quadric_decimation(face_count=n))
    cache, tiles = {}, {}
    pattern = OverhangingTerrainPattern()
    for i, part in enumerate(pattern.mesh_parts):
        if i % 100 == 0:
            print('template', i, 'of', len(pattern.mesh_parts), flush=True)
        part.minimal_triangles = False
        if getattr(part, 'wall', None) is not None:
            part.wall.minimal_triangles = False
        if hasattr(part, 'height_map'):
            # Many noise configurations in the original share their random seed.
            key = (part.height_map.tobytes(), part.target_num_faces)
        else:
            key = part.name
        if key not in cache:
            mesh = get_mesh_gen(part)(part)
            cache[key] = mesh
        base = MeshTile(part.name, cache[key], mesh_dim=part.dim, weight=part.weight)
        for tile in base.get_all_tiles(rotations=part.rotations, flips=part.flips):
            tiles[tile.name] = tile
    print('WFC variants', len(tiles), flush=True)
    return tiles


def connections(cm):
    """Exact reverse-edge equality like upstream, avoiding a quadratic boolean tensor."""
    opposite = defaultdict(list)
    for i, edges in cm.edge_types_of_tiles.items():
        for d, profile in edges.items():
            opposite[(-d[0], -d[1]), profile[::-1]].append(i)
    return {i: {d: opposite[d, profile] for d, profile in edges.items()}
            for i, edges in cm.edge_types_of_tiles.items()}


def solve(tiles, seed):
    solver = WFCSolver(shape=(N, N), dimensions=2, seed=seed)
    for tile in tiles.values():
        solver.register_tile(*tile.get_dict_tile())
    solver.cm.get_connection_dict = lambda: connections(solver.cm)
    with redirect_stdout(io.StringIO()):
        wave = solver.run([('floor', (N//2, N//2))], max_steps=10000)
    names = np.array(solver.names)[wave]
    order = solver.wfc.wave.wave_order.copy()
    assert np.array_equal(np.sort(order.ravel()), np.arange(N*N))
    for j, i in np.ndindex(names.shape):
        tile = tiles[names[j, i]]
        for dj, di, a, b in [(0, 1, 'right', 'left'), (1, 0, 'down', 'up')]:
            if i+di < N and j+dj < N:
                assert tile.edges[a] == tiles[names[j+dj, i+di]].edges[b][::-1]
    solver.wfc.history.clear()
    return names, order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', type=int, default=list(range(10)))
    args = parser.parse_args()
    tiles = library()
    for idx in args.ids:
        folder = args.out / str(idx)
        folder.mkdir(parents=True, exist_ok=True)
        seed = 31041 + idx
        print('Solving', seed, flush=True)
        names, order = solve(tiles, seed)
        gc.collect()
        stats = dict(Counter(n.split('_')[0] for n in names.ravel()))
        print('Solved', idx, stats, flush=True)
        np.save(folder/'wave_order.npy', order)
        np.save(folder/'names.npy', names)
        make_scene(tiles, names, folder, seed, stats)


def merge_blocks(mesh):
    """Coalesce coplanar source boxes. Preserve thin floating treads and air gaps."""
    v = np.round(mesh.vertices.view(np.ndarray).reshape(-1,8,3), 6)
    low, high = v.min(1), v.max(1)
    assert np.all((v == low[:,None]) | (v == high[:,None]))
    boxes = set()
    for a,b in zip(low,high):
        if b[2] > -.9 + 1.e-5:
            boxes.add((*a,*b))
    for axis in (0,1):
        groups = defaultdict(list)
        for item in boxes:
            keys = tuple(v for k,v in enumerate(item) if k%3 != axis)
            groups[keys].append(item)
        boxes = []
        for group in groups.values():
            active = []
            for item in sorted(group, key=lambda b:b[axis]):
                if active and active[-1][axis+3] == item[axis]:
                    active[-1][axis+3] = item[axis+3]
                else:
                    active.append(list(item))
            boxes.extend(active)
    return sorted(boxes)


def field(mesh):
    """Sample the actual ramp/noise mesh including its floor at 2 cm spacing."""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces,np.uint32))
    rays = np.zeros((101,101,6), np.float32)
    u = np.linspace(-.99999,.99999,101)
    rays[:,:,0],rays[:,:,1] = np.meshgrid(u,u)
    rays[:,:,2],rays[:,:,5] = 4., -1.
    return np.maximum(.1, 5. - scene.cast_rays(rays,nthreads=1)['t_hit'].numpy())


def make_scene(tiles, names, folder, seed, stats):
    # The original emits boxes relative to the tile centre at z = 0. Shift
    # the whole scene by +1 so z=0 is the bottom of the 10 cm foundation.
    cfg = OverhangingPattern()
    boxes, overhead, fields, origins = [], [], [], []
    random.seed(seed+901)
    np.random.seed(seed+901)
    for j,i in np.ndindex(names.shape):
        name = names[j,i]
        offset = np.array([2*i+1, 2*(N-j)-1, 1.])
        mesh = tiles[name].get_mesh().copy()
        if name.startswith(('perlin','ramp')):
            fields.append(field(mesh))
            origins.append(offset[:2])
        else:
            for bounds in merge_blocks(mesh):
                lo, hi = np.reshape(bounds,(2,3)) + offset
                boxes.append([*((lo+hi)/2), *((hi-lo)/2)])
        if np.random.random() < cfg.overhanging_prob:
            # The paper illustrates upright stacks. Upstream provides both
            # grid overhangs and free-rotated boxes. Reserve some for Go2 gaps.
            kind = np.random.random()
            if kind < .82:
                part = copy(random.choice(cfg.overhanging_cfgs))
                if kind < .24:
                    part.gap_mean = float(np.random.uniform(.325, .362))
                    part.gap_std = .006
                    part.box_grid_n = 3
                part.mesh = mesh
                new = get_cfg_gen(part)(part)
                blocks = get_mesh_gen(new)(new)
                for bounds in merge_blocks(blocks):
                    lo, hi = np.reshape(bounds,(2,3)) + offset
                    overhead.append([*((lo+hi)/2), *((hi-lo)/2), 1.,0.,0.,0.])
            else:
                part = copy(random.choice(cfg.floating_box_cfgs))
                part.mesh = mesh
                new = get_cfg_gen(part)(part)
                for dims, mat in zip(new.box_dims, new.transformations):
                    pos = mat[:3,3]+offset-[0.,0.,1.]
                    quat = trimesh.transformations.quaternion_from_matrix(mat)
                    overhead.append([*pos, *(np.asarray(dims)/2), *quat])
    stats.update(seed=seed, boxes=len(boxes), overhangs=len(overhead),
                 fields=len(fields), source=PIN, variants=len(tiles))
    print(folder, stats, flush=True)
    np.savez_compressed(folder/'solids.npz', boxes=boxes, roofs=overhead,
                        fields=np.asarray(fields,dtype=np.float32), origins=origins)
    (folder/'manifest.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__ == '__main__':
    main()
