import json
import unittest
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from course38.grid import Grid
from course38.obstacle import allowed, connected, positions
from course38.world import prepare


class MazeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("config/mission.json").read_text())
        sx, sy = self.cfg["start"]
        self.goals = [(sx - x, sy - y) for x, y in self.cfg["offsets"]]
        self.blocks = [(*self.cfg["obstacle"], 0.6)]
        self.path = [(-5.9, 2.7), (-5.9, 6.7)]

    def test_all_points_reachable(self):
        for blocks in ([], self.blocks):
            self.assertTrue(connected(self.cfg["start"], self.goals, blocks, self.cfg))
        self.assertFalse(connected(self.cfg["start"], [(-4, -0.8)], [], self.cfg))

    def test_random_choices_preserve_route(self):
        valid = positions(self.path, self.goals, self.blocks, self.cfg)
        self.assertGreater(len(valid), 1)
        for point in valid:
            self.assertTrue(
                connected(
                    self.path[0], self.goals, self.blocks + [(*point, 0.36)], self.cfg
                )
            )

    def test_visible_path_for_insertion(self):
        grid = Grid(self.cfg["resolution"])
        center = (-5.9, 5.5)
        self.assertFalse(
            allowed(center, self.path, self.goals, self.blocks, self.cfg, grid)
        )
        grid.values.fill(0)
        self.assertFalse(
            allowed(
                center,
                [(-5.9, 3.7), self.path[-1]],
                self.goals,
                self.blocks,
                self.cfg,
                grid,
            )
        )
        self.assertTrue(
            allowed(center, self.path, self.goals, self.blocks, self.cfg, grid)
        )
        i, j = grid.cell((-5.9, 4.7))
        grid.values[j, i] = 100
        self.assertFalse(
            allowed(center, self.path, self.goals, self.blocks, self.cfg, grid)
        )

    def test_invalid_positions(self):
        for point in [
            self.path[0],
            self.goals[1],
            (-7.05, 2),
            (-6.6, -2.0),
            tuple(self.cfg["obstacle"]),
        ]:
            self.assertFalse(
                allowed(point, self.path, self.goals, self.blocks, self.cfg)
            )

    @patch("course38.world.spawn")
    @patch(
        "course38.world.subprocess.check_output",
        return_value="/world/maze/create/blocking",
    )
    def test_spawned_models(self, services, spawn):
        for scenario in ("clear", "static", "dynamic", "combined"):
            spawn.reset_mock()
            prepare(scenario, self.cfg)
            models = [ET.fromstring(call.args[0]) for call in spawn.call_args_list]
            names = [model.get("name") for model in models]
            expected = ["iris"]
            if scenario in ("static", "combined"):
                expected.insert(0, "barrier")
            self.assertEqual(names, expected)
            self.assertEqual(
                models[-1].findtext("include[uri='model://lidar_2d']/uri"),
                "model://lidar_2d",
            )
