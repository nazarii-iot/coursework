from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch
from time import monotonic
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from course38.grid import Grid
from course38.follower import velocity
from course38.mission import Mission
from course38.obstacle import insert_obstacle


class MissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        config = json.loads(Path("config/mission.json").read_text())
        self.node = Mission(Path(self.temp.name), config)

    def tearDown(self):
        self.node.telemetry.close()
        self.node.destroy_node()
        self.temp.cleanup()

    def test_stale_data(self):
        node = self.node
        for source in ("map", "armed", "TF"):
            with self.subTest(source=source):
                node.stamps = dict.fromkeys(("odom", "scan", "map", "armed"), monotonic())
                node.transform_age = Mock(return_value=4.0 if source == "TF" else 0.0)
                if source != "TF":
                    node.stamps[source] -= 4
                with self.assertRaisesRegex(RuntimeError, f"Застарілі.*{source}=4"):
                    node.check()

    def test_critical_range_and_mission_timeout(self):
        node = self.node
        node.transform_age = lambda: 0.0
        node.armed = True
        node.started = monotonic()
        node.stamps = dict.fromkeys(("odom", "scan", "map", "armed"), monotonic())
        scan = LaserScan(range_min=0.1, range_max=10.0, ranges=[float("nan"), 0.35])
        node.scan(scan)
        with self.assertRaisesRegex(RuntimeError, "критична"):
            node.check()
        scan.ranges = [4.0]
        node.scan(scan)
        node.started -= node.cfg["mission_timeout"] + 1
        with self.assertRaisesRegex(RuntimeError, "Тайм-аут"):
            node.check()

    def test_odometry_distance(self):
        msg = Odometry()
        self.node.odom(msg)
        self.node.started = monotonic()
        msg.pose.pose.position.x = 3.0
        msg.pose.pose.position.y = 4.0
        self.node.odom(msg)
        self.assertEqual(self.node.metrics["actual_m"], 5.0)

    def test_checkpoint_uses_gazebo_position(self):
        node = self.node
        msg = Odometry()
        node.odom(msg)
        node.started = monotonic()
        node.step = Mock()
        node.check = Mock(side_effect=RuntimeError("Поза допуском"))
        goal = (1.0, 0.0)
        msg.pose.pose.position.x = 0.75
        with patch.object(node.tf, "lookup_transform") as lookup:
            shift = lookup.return_value.transform.translation
            shift.x, shift.y = 0.1, 0.0
            node.odom(msg)
        with self.assertRaisesRegex(RuntimeError, "Поза допуском"):
            node.leg(goal, "stable", False)
        msg.pose.pose.position.x = 0.85
        node.odom(msg)
        node.leg(goal, "stable", False)
        self.assertAlmostEqual(node.metrics["errors_m"][0], 0.15)

    def test_monitored_ascent_checks_even_at_target_height(self):
        node = self.node
        node.check = Mock(side_effect=RuntimeError("Застарілі дані"))
        with self.assertRaisesRegex(RuntimeError, "Застарілі"):
            node.wait_for(lambda: True, 1, "Тайм-аут зльоту", monitor=True)

    def test_publish_plan(self):
        node = self.node
        node.odom(Odometry())
        node.grid.values.fill(0)
        mask = node.grid.blocked(0.8)
        self.assertEqual(node.plan(mask, (1.0, 0.0), "stable"), [(1.0, 0.0)])
        self.assertEqual(node.metrics["axial"], 10)
        mask[:, :] = True
        self.assertEqual(node.plan(mask, (1.0, 0.0), "stable"), [])

    def test_small_drift_at_takeoff(self):
        node = self.node
        node.odom(Odometry())
        grid = node.grid
        grid.values.fill(0)
        x, y = grid.cell((-0.85, -0.85))
        grid.values[y, :] = grid.values[:, x] = 100
        mask = grid.blocked(node.cfg["margin"])
        node.nearest = 0.89
        goal = (1.0, 1.0)
        entry = grid.point(grid.cell(node.cfg["start"]))
        for position in [(-0.001, 0.0), (0.0, -0.001), (-0.001, -0.001)]:
            node.position = position
            i, j = grid.cell(position)
            for mode in ("off", "once", "stable"):
                previous = node.metrics["turns"]
                route = node.plan(mask, goal, mode)
                self.assertEqual(node.route_log[-1][:2], [position, entry])
                self.assertEqual(route[-1], goal)
                if mode == "stable":
                    expected = 0 if position[0] == position[1] else 1
                    self.assertEqual(node.metrics["turns"] - previous, expected)
                self.assertTrue(mask[j, i])

    def test_unsafe_start_transition(self):
        node = self.node
        node.odom(Odometry())
        node.position = (-0.001, -0.001)
        grid = node.grid
        grid.values.fill(0)
        x, y = grid.cell(node.position)
        mask = grid.blocked(node.cfg["margin"])
        mask[y, x] = True
        for nearest in (0.79, 0.85, float("inf"), float("nan")):
            node.nearest = nearest
            self.assertEqual(node.plan(mask, (1.0, 1.0), "stable"), [])
        node.nearest = 0.9
        for value in (-1, 100):
            grid.values[y, x + 1] = value
            self.assertEqual(node.plan(mask, (1.0, 1.0), "stable"), [])
        self.assertFalse(node.route_log)

    def test_replan_near_wall_after_checkpoint(self):
        node = self.node
        node.odom(Odometry())
        node.metrics["errors_m"].append(0.17)
        node.position = (-9.0023, 7.9428)
        node.nearest = 0.8967
        node.grid.values.fill(0)
        wall, _ = node.grid.cell((-9.85, 7.95))
        node.grid.values[:, wall] = 100
        x, y = node.grid.cell(node.position)
        self.assertTrue(node.grid.blocked(node.cfg["margin"])[y, x])
        entry = node.grid.point((x + 1, y))
        goal = (-8.05, -0.2)
        node.check = Mock()
        for mode in ("off", "once", "stable"):
            with self.subTest(mode=mode):
                node.command = Mock()
                node.step = Mock(side_effect=[None, RuntimeError("кінець кроку")])
                with self.assertRaisesRegex(RuntimeError, "кінець кроку"):
                    node.leg(goal, mode, False)
                self.assertEqual(node.route_log[-1][:2], [node.position, entry])
                self.assertEqual(node.route_log[-1][-1], goal)
                expected = velocity(node.position, entry, node.cfg["speed"])
                commands = [c.args for c in node.command.call_args_list]
                self.assertEqual(commands, [(expected,), (expected,)])

    def test_replan_rejects_unsafe_neighbor(self):
        node = self.node
        node.metrics["errors_m"].append(0.17)
        node.position = (-9.0023, 7.9428)
        grid = node.grid
        grid.values.fill(0)
        current = grid.cell(node.position)
        x, y = current
        mask = np.ones_like(grid.values, dtype=bool)
        mask[y, x + 1] = False
        for nearest in (0.84, float("inf"), float("nan")):
            node.nearest = nearest
            self.assertEqual(node.start_cell(mask), current)
        node.nearest = 0.90
        for i in (x, x + 1):
            for value in (-1, 100):
                grid.values[y, i] = value
                self.assertEqual(node.start_cell(mask), current)
            grid.values[y, i] = 0
        mask[y, x + 1] = True
        self.assertEqual(node.start_cell(mask), current)

    def test_plan_uses_configured_neighbors(self):
        node = self.node
        node.odom(Odometry())
        node.grid.values.fill(0)
        node.cfg["planner"].update(neighbors=4, heuristic_type="manhattan")
        mask = node.grid.blocked(node.cfg["margin"])
        self.assertTrue(node.plan(mask, (0.5, 0.5), "off"))
        self.assertEqual(node.metrics["diagonal"], 0)
        self.assertGreater(node.metrics["axial"], 0)

    def test_reserve_does_not_force_long_detour(self):
        node = self.node
        node.odom(Odometry())
        node.grid.values.fill(0)
        base = node.grid.blocked(0.8)
        reserve = base.copy()
        x, y = node.grid.cell((1.0, 0.0))
        reserve[y - 25 : y + 25, x] = True
        goal = (2.0, 0.0)
        self.assertEqual(node.plan(base, goal, "stable", reserve_mask=reserve), [goal])
        self.assertEqual(len(node.route_log), 1)
        base[y, x] = True
        self.assertGreater(
            len(node.plan(base, goal, "stable", reserve_mask=reserve)), 1
        )

    def test_failed_service(self):
        f = Mock()
        f.done.return_value = True
        f.result.return_value.success = False
        self.node.commands["land"] = Mock()
        self.node.commands["land"].call_async.return_value = f
        with self.assertRaisesRegex(RuntimeError, "land"):
            self.node.call("land")

    def test_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "Посадка"):
            self.node.wait_for(lambda: False, 0, "Посадка")

    def test_approach_inside_goal_tolerance(self):
        node = self.node
        node.odom(Odometry())
        node.grid.values.fill(0)
        mask = node.grid.blocked(0.8)
        goal = (1.05, 0.05)
        x, y = node.grid.cell(goal)
        self.assertEqual(node.plan_within_tolerance(mask, goal, "stable"), [])
        mask[y, x] = True
        route = node.plan_within_tolerance(mask, goal, "stable")
        self.assertTrue(route)
        px, py = node.grid.cell(route[-1])
        self.assertFalse(mask[py, px])
        self.assertLess(
            np.linalg.norm(np.subtract(goal, route[-1])), node.cfg["tolerance"]
        )

    def test_blocked_goal(self):
        node = self.node
        node.check = Mock()
        node.step = Mock()
        node.position = (0.0, 0.0)
        node.cfg["plan_timeout"] = 0
        node.grid.values.fill(100)
        with self.assertRaisesRegex(RuntimeError, "Немає шляху"):
            node.leg((2.0, 0.0), "stable", False)
        self.assertEqual(node.last_cmd, (0.0, 0.0))

    def test_ignore_manual_request_on_clear_route(self):
        node = self.node
        node.odom(Odometry())
        goal = (2.0, 0.0)
        node.grid.values.fill(0)
        arrival = Odometry()
        arrival.pose.pose.position.x = goal[0]
        node.check = Mock()
        node.step = Mock(side_effect=lambda *_: node.odom(arrival))
        node.plan = Mock(return_value=[goal])
        node.add_block = Mock()
        (node.folder / "request.json").write_text("[1, 0]")
        node.leg(goal, "stable", None)
        node.add_block.assert_not_called()

    def test_intermediate_tolerance_for_all_modes(self):
        node = self.node
        node.position = (0.0, 0.0)
        corner, goal = (0.0, 0.2), (2.0, 0.2)
        node.grid.values.fill(0)
        node.check = Mock()
        node.step = Mock(side_effect=RuntimeError("кінець кроку"))
        for mode in ("off", "once", "stable"):
            for limit, target in ((0.25, goal), (0.12, corner)):
                with self.subTest(mode=mode, limit=limit):
                    node.cfg["path_tolerance"] = limit
                    node.plan = Mock(return_value=[corner, goal])
                    node.command = Mock()
                    with self.assertRaisesRegex(RuntimeError, "кінець кроку"):
                        node.leg(goal, mode, False)
                    node.command.assert_called_once_with(
                        velocity(node.position, target, node.cfg["speed"])
                    )

    def test_keep_corner_and_clearance(self):
        node = self.node
        node.grid = Grid(0.1, origin=(0, 0), shape=(30, 30))
        base = np.zeros((30, 30), dtype=bool)
        base[0, 1] = True
        reserve = base.copy()
        reserve[0, 0] = reserve[0, 14] = True
        node.grid.blocked = Mock(side_effect=[base, reserve])
        node.position, corner, goal = (0.05, 0.05), (0.05, 0.15), (2.05, 0.15)
        node.plan = Mock(return_value=[corner, goal])
        node.check = Mock()
        node.command = Mock()
        node.step = Mock(side_effect=RuntimeError("кінець кроку"))
        with self.assertRaisesRegex(RuntimeError, "кінець кроку"):
            node.leg(goal, "stable", False)
        mask = node.plan.call_args.args[4]
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1] and mask[0, 14])
        node.command.assert_called_once_with(
            velocity(node.position, corner, node.cfg["speed"])
        )

    @patch("course38.world.subprocess.run")
    def test_failed_spawn(self, run):
        run.return_value.stdout = "data: false"
        with self.assertRaises(RuntimeError):
            insert_obstacle(-2.0, 0.0)
