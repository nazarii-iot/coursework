import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from course38.grid import Grid
from course38.mission import Mission


class ManualPlacementTests(unittest.TestCase):
    @patch("course38.mission.positions", return_value=[(-5.51, 5.49)])
    def test_automatic_insertion_waits_for_a_choice(self, positions):
        node = Mock(position=(-5.2, 2.2))
        self.assertIsNone(Mission.add_block(node, [(-5.6, 7.1)], False))
        node.check.assert_not_called()

    def test_accept_or_reject_requested_coordinates(self):
        cfg = json.loads(Path("config/mission.json").read_text())
        sx, sy = cfg["start"]
        goals = [(sx - x, sy - y) for x, y in cfg["offsets"]]
        with TemporaryDirectory() as name, patch(
            "course38.mission.insert_obstacle"
        ) as insert:
            node = Mock(
                folder=Path(name),
                cfg=cfg,
                goals=goals,
                position=(-5.9, 2.7),
                grid=Grid(cfg["resolution"]),
                blocks=[(*cfg["obstacle"], 0.6)],
                metrics={"replans": 2},
            )
            node.grid.values.fill(0)
            for coordinate, accepted in [((-5.9, 2.7), False), ((-5.9, 5.5), True)]:
                (node.folder / "request.json").write_text(json.dumps(coordinate))
                self.assertEqual(Mission.add_block(node, [(-5.9, 6.7)], True), accepted)
            insert.assert_called_once_with(-5.9, 5.5, 0.36)
            self.assertEqual(node.spawn_replans, 2)
