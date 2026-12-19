#
# Copyright (c) 2023, Takahiro Miki. All rights reserved.
# Licensed under the MIT license. See the accompanying LICENSE file.
#
"""Adapted from leggedrobotics/terrain-generator, commit 7be9d9a6,
terrain_generator/wfc/wfc.py. Only Wave and the weighted 2-D core are
needed. Use local random state, omit progress bars and mesh dependencies.
"""
import numpy as np


class Wave:
    def __init__(self, n_tiles: int, shape: list, dimensions: int = 2):
        self.n_tiles = n_tiles
        self.shape = shape
        self.dimensions = dimensions
        self.wave = np.zeros(shape, dtype=np.int32)
        self.valid = np.ones((self.n_tiles, *shape), dtype=bool)
        self.is_collapsed = np.zeros(shape, dtype=bool)
        self.wave_order = np.zeros_like(self.wave)


class WFCCore:
    """Wave Function Collapse algorithm implementation."""

    def __init__(self, connections, shape, tile_weights, seed):
        self.n_tiles = len(tile_weights)
        self.connections = connections
        self.shape = shape
        self.dimensions = 2
        self.wave = Wave(self.n_tiles, shape)
        self.tile_weights = np.asarray(tile_weights)
        self.rng = np.random.default_rng(seed)

    def _get_neighbours(self, idx):
        """Get the neighbours of a given tile."""
        neighbours = np.tile(idx, (len(self.connections[0]), 1))
        d_idx = np.array(list(self.connections[0]))
        neighbours += d_idx
        # Remove out of bounds neighbours
        neighbours = neighbours[np.all(neighbours >= 0, axis=1) & np.all(neighbours < self.shape, axis=1)]
        directions = neighbours - idx
        return neighbours, directions

    def _get_possible_tiles(self, tile_id, directions):
        """Get the constraints of a given tile.
        Based on the tile's connections and the directions of the neighbours."""
        possible_tiles = []
        for direction in directions:
            d = tuple(direction)
            possible_tiles.append(self.connections[tile_id][d])
        return possible_tiles

    def _update_wave(self, idx: np.ndarray, tile_id: int):
        self.wave.wave[tuple(idx)] = tile_id
        self.wave.wave_order[tuple(idx)] = self.wave.is_collapsed.sum()
        self.wave.is_collapsed[tuple(idx)] = True
        self.wave.valid[(slice(None),) + tuple(idx)] = False
        self.wave.valid[(tile_id,) + tuple(idx)] = True
        self._update_validity(idx, tile_id)

    def _update_validity(self, new_idx: np.ndarray, tile_id: int):
        neighbours, directions = self._get_neighbours(new_idx)
        possible_tiles = self._get_possible_tiles(tile_id, directions)
        non_possible_tiles = [np.setdiff1d(np.arange(self.n_tiles), pt) for pt in possible_tiles]
        for neighbor, tiles in zip(neighbours, non_possible_tiles):
            self.wave.valid[(tiles,) + tuple(neighbor)] = False

    def init(self, idx, tile_id):
        if not self.wave.valid[(tile_id,) + tuple(idx)]:
            raise ValueError(f'Incompatible fixed tile at {idx}')
        self._update_wave(np.asarray(idx), tile_id)

    def weighted_random_observe(self, idx):
        """Observe a random tile."""
        valid_tiles = np.arange(self.n_tiles)[self.wave.valid[(slice(None),) + tuple(idx)]].astype(int)
        valid_tile_weights = self.tile_weights[valid_tiles]
        tile_id = self.rng.choice(valid_tiles, p=valid_tile_weights / np.sum(valid_tile_weights))
        return tile_id

    def solve(self):
        # The complete set of binary corner patterns always admits an
        # extension. Consider diagonal neighbours as well as common edges.
        while not self.wave.is_collapsed.all():
            entropy = self.wave.valid.sum(axis=0)
            entropy[self.wave.is_collapsed] = self.n_tiles + 1
            if entropy.min() == 0:
                raise ValueError("Incompatible corner constraints")
            candidates = np.argwhere(entropy == entropy.min())
            idx = candidates[self.rng.integers(len(candidates))]
            self._update_wave(idx, self.weighted_random_observe(idx))
        return self.wave.wave
