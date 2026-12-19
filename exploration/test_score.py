"""Regression tests for offline occupancy and reachable-space scores."""

import json
import unittest

import numpy as np

from exploration.score import evaluate, reachable_mask


class ScoreTests(unittest.TestCase):
    def setUp(self):
        # A 3 m thick solid wall seals off the eastern half of the map.
        self.grid = np.zeros((7, 10), dtype=np.int8)
        self.boxes = [(4., 0., 7., 7.)]
        self.start = (1.5, 2.5)

    def score(self, radius=0.):
        return evaluate(self.grid, self.boxes, self.start, 1., radius)

    def test_sealed_room_and_wall_interior_are_not_surfaces(self):
        self.grid[:, :4] = 1
        self.grid[:, 4] = 2
        result = self.score()
        self.assertEqual(result["surface_cells"], 7)
        self.assertEqual(result["boundary_recall"], 1.)
        self.assertEqual(result["reachable_cells"], 28)
        self.assertEqual(result["reachable_coverage"], 1.)
        self.assertEqual(result["observed_fraction"], .5)

    def test_unsafe_free_and_false_occupied(self):
        self.grid[:, :5] = 1  # One wall column predicted free.
        self.grid[:, 2] = 2   # One free column predicted occupied.
        result = self.score()
        self.assertEqual(result["unsafe_free_cells"], 7)
        self.assertEqual(result["unsafe_free_fraction"], 7 / 28)
        self.assertEqual(result["known_accuracy"], 21 / 35)
        self.assertEqual(result["reachable_coverage"], 21 / 28)

    def test_boundary_tolerance_is_one_cell_per_axis(self):
        for col, expected in [(3, 1.), (4, 1.), (5, 1.), (6, 0.)]:
            with self.subTest(column=col):
                self.grid.fill(0)
                self.grid[:, col] = 2
                result = self.score()
                for key in ("boundary_precision", "boundary_recall", "boundary_f1"):
                    self.assertEqual(result[key], expected)

    def test_narrow_doorway_excludes_larger_disk(self):
        # A one-cell gap admits a small disk but blocks a 1.2 m diameter disk.
        self.boxes = [(4., 0., 5., 3.), (4., 4., 5., 7.)]
        self.grid[:, :4] = 1
        for radius, reaches_east in [(.4, True), (.6, False)]:
            with self.subTest(radius=radius):
                mask = reachable_mask(self.grid.shape, self.boxes, self.start, 1., radius)
                self.assertEqual(mask.dtype, np.bool_)
                self.assertEqual(mask.shape, self.grid.shape)
                self.assertEqual(mask[3, 7], reaches_east)
                result = self.score(radius)
                self.assertEqual(result["reachable_cells"], mask.sum())
                self.assertEqual(result["covered_cells"], mask[:, :4].sum())
                self.assertAlmostEqual(result["reachable_coverage"],
                                       mask[:, :4].sum() / mask.sum())

    def test_unknown_grid_has_finite_zero_scores(self):
        result = self.score()
        json.dumps(result, allow_nan=False)
        for key in ("observed_fraction", "known_accuracy", "unsafe_free_fraction",
                    "reachable_coverage", "boundary_f1"):
            self.assertEqual(result[key], 0.)


if __name__ == "__main__":
    unittest.main()
