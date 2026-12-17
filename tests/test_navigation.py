import math
import unittest
import numpy as np
from course38.follower import reached, velocity
from course38.grid import Grid, clear
from course38.planner import astar, count_turns, heuristic, length, smooth


class GridTests(unittest.TestCase):
    def test_scan_matching(self):
        grid = Grid(1, (0, 0), (20, 20))
        grid.values[:, 10] = 100
        angles = np.linspace(-0.5, 0.5, 21)
        ranges = 5 / np.cos(angles)
        self.assertEqual(grid.match_scan((4.5, 10.5), 0, angles, ranges, 0.1, 15)[0], 1)
        self.assertEqual(
            grid.match_scan((5.5, 10.5), 0, angles, ranges, 0.1, 15), (0.0, 0.0)
        )

    def test_coordinates(self):
        grid = Grid(0.1)
        self.assertEqual(grid.cell((-11.01, -11)), (-1, 0))
        self.assertEqual(grid.cell(grid.point((37, 25))), (37, 25))

    def test_rays(self):
        g = Grid(1, (0, 0), (5, 6))
        for _ in range(2):
            g.scan(
                (0.5, 1.5), 0, np.array([0.0, 1.57]), np.array([3.0, math.nan]), 0.1, 5
            )
        self.assertEqual(list(g.values[1, :5]), [0, 0, 0, 100, -1])
        self.assertTrue(g.blocked(1)[1, 2])
        self.assertFalse(g.blocked(1)[1, 1])

    def test_wall_survives_an_isolated_free_ray(self):
        grid = Grid(1, (0, 0), (5, 6))

        def scan(distance):
            grid.scan((0.5, 1.5), 0, np.array([0.0]), np.array([distance]), 0.1, 5)

        scan(2.0)
        scan(2.0)
        scan(5.0)
        self.assertEqual(grid.values[1, 2], 100)
        scan(2.0)
        scan(5.0)
        scan(5.0)
        self.assertEqual(grid.values[1, 2], 100)
        scan(5.0)
        self.assertEqual(grid.values[1, 2], 0)

    def test_diagonal_corner(self):
        mask = np.zeros((3, 3), bool)
        mask[1, 0] = True
        self.assertFalse(clear(mask, (0, 0), (2, 2)))
        self.assertFalse(clear(mask, (2, 2), (0, 0)))
        self.assertFalse(clear(mask, (-1, 0), (0, 0)))

    def test_partial_block_scan(self):
        grid = Grid(0.1)
        x, y = grid.cell((-7.55, 7.55))
        grid.values[y : y + 4, x] = 100
        solid = grid.planning_obstacles((-5.39, 7.03), 0.8)
        mask = grid.blocked(0.8, solid)
        for a, b in [
            ((-8.15, 8.55), (-8.55, 8.25)),
            ((-8.45, 8.35), (-8.75, 7.75)),
        ]:
            self.assertFalse(clear(mask, grid.cell(a), grid.cell(b)))
        self.assertTrue(clear(mask, grid.cell((-8.95, 8.95)), grid.cell((-8.95, 7.05))))
        self.assertEqual(np.count_nonzero(grid.values == 100), 4)

    def test_separated_faces_leave_passage_open(self):
        grid = Grid(0.1)
        x, y = grid.cell((-7.85, 7.55))
        grid.values[y, x : x + 4] = 100
        grid.values[y + 3, x + 1 : x + 4] = 100
        grid.values[y + 23, :] = 100
        solid = grid.planning_obstacles((-8.2, 1.1), 0.8)
        mask = grid.blocked(0.8, solid)
        self.assertTrue(solid[y + 1, x + 1])
        self.assertTrue(clear(mask, (x - 12, y + 13), (x + 15, y + 13)))


class PlannerTests(unittest.TestCase):
    def test_turns_between_segments(self):
        self.assertEqual(count_turns([]), 0)
        self.assertEqual(count_turns([(0, 0), (1, 0), (1, 0), (1, 1), (1, 0)]), 2)
        self.assertEqual(count_turns([(2, 0), (1, 1e-12), (0, 0)]), 0)

    def test_optimal_empty_grid(self):
        mask = np.zeros((8, 8), bool)
        path, count = astar(mask, (0, 0), (5, 2))
        self.assertGreater(count, 0)
        self.assertAlmostEqual(length(path), 3 + 2 * math.sqrt(2))
        self.assertAlmostEqual(length(path), heuristic((0, 0), (5, 2)))

    def test_configured_neighbors_and_heuristic(self):
        mask = np.zeros((4, 4), bool)
        path, _ = astar(mask, (0, 0), (2, 2), neighbors=4, heuristic_type="manhattan")
        self.assertEqual(length(path), 4)
        self.assertEqual(heuristic((0, 0), (2, 2), "manhattan"), 4)
        with self.assertRaises(ValueError):
            astar(mask, (0, 0), (2, 2), neighbors=5)

    def test_no_path(self):
        mask = np.eye(4, dtype=bool)
        for start, end in [((0, 0), (2, 1)), ((1, 0), (0, 1)), ((1, 0), (4, 0))]:
            self.assertEqual(astar(mask, start, end)[0], [])

    def test_equal_endpoints(self):
        mask = np.zeros((2, 2), bool)
        self.assertEqual(astar(mask, (0, 1), (0, 1)), ([(0, 1)], 1))

    def test_smoothing(self):
        mask = np.zeros((1, 9), bool)
        path = [(x, 0) for x in range(9)]
        self.assertEqual(smooth(mask, path, "off"), path)
        self.assertEqual(smooth(mask, path, "once"), path[::2])
        self.assertEqual(smooth(mask, path, "stable"), [path[0], path[-1]])

    def test_safe_detour(self):
        mask = np.zeros((6, 8), bool)
        mask[2:5, 4] = True
        path, _ = astar(mask, (1, 3), (6, 3))
        path = smooth(mask, path, "stable")
        self.assertGreater(len(path), 2)
        self.assertTrue(all(clear(mask, a, b) for a, b in zip(path, path[1:])))


class FollowerTests(unittest.TestCase):
    def test_speed(self):
        self.assertAlmostEqual(math.hypot(*velocity((0, 0), (-3, 4), 0.6)), 0.6)
        self.assertEqual(velocity((1, 0), (1, 0), 0.6), (0.0, 0.0))
        self.assertLess(velocity((0, 0), (0.2, 0), 0.6)[0], 0.6)

    def test_tolerance(self):
        self.assertTrue(reached((0, 0), (0, 0.2), 0.2))
        self.assertFalse(reached((0, 0), (0, 0.2001), 0.2))
