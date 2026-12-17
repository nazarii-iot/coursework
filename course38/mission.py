import csv
import json
import math
import random
import subprocess
from time import monotonic, perf_counter
from itertools import pairwise
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformException
from .follower import reached, velocity
from .grid import Grid, clear
from .planner import astar, smooth, length, count_turns
from .obstacle import DYNAMIC_WIDTH, allowed, insert_obstacle, positions


class Mission(Node):
    def __init__(self, folder, config):
        super().__init__("mission")
        self.cfg, self.folder = config, folder
        self.grid = Grid(config["resolution"])
        self.vel = self.create_publisher(Twist, "velocity", 1)
        self.path = self.create_publisher(
            RosPath,
            "planned_path",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.commands = {
            s: self.create_client(Trigger, s)
            for s in ("guided", "arm", "takeoff", "land")
        }
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.stamps = {}
        self.create_subscription(Odometry, "odom", self.odom, 1)
        self.create_subscription(LaserScan, "scan", self.scan, 1)
        self.create_subscription(OccupancyGrid, "map", self.map, 1)
        self.create_subscription(Bool, "armed", self.state, 1)
        self.position = None
        self.measured_speed = 0.0
        self.armed = self.flying = False
        self.started = None
        self.nearest = math.inf
        self.route_log = []
        self.spawn_replans = None
        self.telemetry = (folder / "telemetry.csv").open("w", newline="")
        self.writer = csv.writer(self.telemetry)
        self.writer.writerow(
            ["wall_s", "x", "y", "z", "scan_min_m", "vx_cmd", "vy_cmd"]
        )
        self.metrics = dict(
            planned_m=0,
            actual_m=0,
            plan_ms=0,
            expanded=0,
            replans=0,
            axial=0,
            diagonal=0,
            turns=0,
            errors_m=[],
            duration_s=None,
            min_lidar_m=None,
        )
        self.last_cmd = (0.0, 0.0)

    def event(self, text):
        line = f"{monotonic():.3f} {text}"
        print(line, flush=True)
        with (self.folder / "events.txt").open("a") as f:
            print(line, file=f)

    def odom(self, msg):
        p = msg.pose.pose.position
        point = (p.x, p.y)
        now = monotonic()
        if self.position is not None:
            distance = math.dist(self.position, point)
            self.measured_speed = distance / max(0.001, now - self.stamps["odom"])
        if self.started:
            self.metrics["actual_m"] += distance
            self.writer.writerow([now, *point, p.z, self.nearest, *self.last_cmd])
        self.position, self.z = point, p.z
        self.stamps["odom"] = now

    def state(self, msg):
        self.armed = msg.data
        self.stamps["armed"] = monotonic()

    def scan(self, msg):
        if not any(
            msg.range_min <= r <= msg.range_max or r == math.inf for r in msg.ranges
        ):
            return
        self.nearest = min(
            (r for r in msg.ranges if msg.range_min <= r <= msg.range_max),
            default=math.inf,
        )
        if self.started and math.isfinite(self.nearest):
            old = self.metrics["min_lidar_m"]
            self.metrics["min_lidar_m"] = (
                min(old, self.nearest) if old is not None else self.nearest
            )
        self.stamps["scan"] = monotonic()

    def map(self, msg):
        self.grid.values = np.array(msg.data, dtype=np.int8).reshape(
            msg.info.height, msg.info.width
        )
        self.stamps["map"] = monotonic()

    def step(self, duration=0.1):
        end = monotonic() + duration
        while monotonic() < end:
            rclpy.spin_once(self, timeout_sec=min(0.04, max(0, end - monotonic())))

    def call(self, name):
        fut = self.commands[name].call_async(Trigger.Request())
        end = monotonic() + self.cfg["service_timeout"]
        while not fut.done() and monotonic() < end:
            if name == "takeoff":
                self.check()
            self.step()
        if not fut.done() or not fut.result().success:
            raise RuntimeError(f"Відмова сервісу {name}")
        self.event(name)

    def command(self, v=(0.0, 0.0)):
        msg = Twist()
        msg.linear.x, msg.linear.y = v
        self.vel.publish(msg)
        self.last_cmd = v

    def transform_age(self):
        try:
            t = self.tf.lookup_transform("map", "laser", rclpy.time.Time())
            return (
                self.get_clock().now()
                - rclpy.time.Time.from_msg(
                    t.header.stamp, clock_type=self.get_clock().clock_type
                )
            ).nanoseconds / 1e9
        except TransformException:
            return math.inf

    def check(self):
        now = monotonic()
        ages = {
            name: now - self.stamps.get(name, -math.inf)
            for name in ("odom", "scan", "map", "armed")
        }
        ages["TF"] = self.transform_age()
        if max(ages.values()) >= self.cfg["data_timeout"]:
            details = ", ".join(f"{key}={age:.2f} с" for key, age in ages.items())
            raise RuntimeError(f"Застарілі дані: {details}")
        if not self.armed or self.nearest < self.cfg["critical"]:
            raise RuntimeError("Роззброєння або критична відстань")
        if now - self.started > self.cfg["mission_timeout"]:
            raise RuntimeError("Тайм-аут місії")

    def wait_for(self, predicate, timeout, error, monitor=False):
        end = monotonic() + timeout
        while True:
            if monitor:
                self.check()
            if predicate():
                return
            if monotonic() > end:
                raise RuntimeError(error)
            self.step()

    def start_cell(self, mask):
        current = self.grid.cell(self.position)
        if clear(mask, current, current) or not math.isfinite(self.nearest):
            return current
        if self.metrics["errors_m"]:
            # Після P1 перевіряємо лише сусідні клітини зі спільною стороною.
            x, y = current
            candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            candidates.sort(key=lambda c: math.dist(self.position, self.grid.point(c)))
        else:
            candidates = [self.grid.cell(self.cfg["start"])]

        # Навіть у кінці короткого переходу має залишитися повний відступ.
        for start in candidates:
            distance = math.dist(self.position, self.grid.point(start))
            if (
                distance <= self.grid.resolution
                and self.nearest - distance >= self.cfg["margin"]
                and clear(mask, start, start)
                and clear(self.grid.values != 0, current, start)
            ):
                return start
        return current

    def plan(self, mask, goal, mode, tick=None, reserve_mask=None):
        if tick is None:
            tick = perf_counter()
        start, end = self.start_cell(mask), self.grid.cell(goal)
        unknown = self.grid.values < 0
        params = self.cfg["planner"]

        def search(blocked):
            path, count = astar(blocked, start, end, unknown, **params)
            self.metrics["expanded"] += count
            return path, count

        cells, count = search(mask)
        if cells and reserve_mask is not None:
            # Додатковий запас не має змушувати дрон обходити весь лабіринт.
            if any(reserve_mask[y, x] for x, y in cells):
                wider, extra = search(reserve_mask)
                count += extra
                detour = (length(wider) - length(cells)) * self.grid.resolution
                if wider and detour <= 2 * self.cfg["margin"]:
                    cells, mask = wider, reserve_mask
            elif all(clear(reserve_mask, a, b) for a, b in pairwise(cells)):
                mask = reserve_mask
        if not cells:
            self.metrics["plan_ms"] += 1000 * (perf_counter() - tick)
            return []
        short = smooth(mask, cells, mode)
        points = [self.position] + [self.grid.point(c) for c in short[1:-1]] + [goal]
        if start != self.grid.cell(self.position):
            points.insert(1, self.grid.point(start))
        msg = RosPath()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in points:
            p = PoseStamped()
            p.header = msg.header
            p.pose.position.x, p.pose.position.y, p.pose.position.z = x, y, self.z
            p.pose.orientation.w = 1.0
            msg.poses.append(p)
        self.path.publish(msg)
        self.metrics["plan_ms"] += 1000 * (perf_counter() - tick)
        self.metrics["planned_m"] += length(points)
        for a, b in pairwise(cells):
            self.metrics["diagonal" if a[0] != b[0] and a[1] != b[1] else "axial"] += 1
        self.metrics["turns"] += count_turns(points)
        self.route_log.append(points)
        self.event(f"План до {goal}, клітин розгорнуто {count}")
        return points[1:]

    def plan_within_tolerance(self, mask, goal, mode):
        tick = perf_counter()
        cell = self.grid.cell(goal)
        if clear(mask, cell, cell):
            return []
        radius = self.cfg["tolerance"]
        steps = math.ceil(radius / self.grid.resolution)
        candidates = []
        for i in range(cell[0] - steps, cell[0] + steps + 1):
            for j in range(cell[1] - steps, cell[1] + steps + 1):
                point = self.grid.point((i, j))
                distance = math.dist(point, goal)
                if distance < radius and clear(mask, (i, j), (i, j)):
                    candidates.append((distance, point))
        for _, point in sorted(candidates):
            route = self.plan(mask, point, mode, tick)
            if route:
                self.event(f"Підхід у межах допуску до контрольної точки {goal}")
                return route
            tick = perf_counter()
        return []

    def add_block(self, route, manual):
        path = [self.position] + route
        choices = positions(path, self.goals, self.blocks, self.cfg, self.grid)
        if not manual and len(choices) < 2:
            return None
        if not choices and not (manual and (self.folder / "request.json").exists()):
            return None
        if manual:
            request = self.folder / "request.json"
            self.command()
            self.event(f"Місця для блока (x, y): {choices}")
            deadline = monotonic() + self.cfg["leg_timeout"]
            while not request.exists():
                self.check()
                if monotonic() > deadline:
                    raise RuntimeError("Не отримано координат блока")
                self.step()
            coordinate = tuple(json.loads(request.read_text()))
            request.unlink()
            path = [self.position] + route
            if not allowed(
                coordinate, path, self.goals, self.blocks, self.cfg, self.grid
            ):
                self.event(
                    "Координати відхилено. Перевірте шлях, стіни, цілі й положення дрона."
                )
                return False
        else:
            coordinate = random.choice(choices)
        self.check()
        insert_obstacle(*coordinate, DYNAMIC_WIDTH)
        self.spawn_replans = self.metrics["replans"]
        (self.folder / "placement.json").write_text(
            json.dumps(
                dict(
                    center=coordinate,
                    width=DYNAMIC_WIDTH,
                    path=path,
                    position=self.position,
                    choices=choices,
                ),
                indent=2,
            )
        )
        self.event(f"Gazebo створив перешкоду {coordinate} на шляху до {route[-1]}")
        return True

    def leg(self, goal, mode, insert):
        route = []
        entry = None
        begin = monotonic()
        waiting = begin
        while not reached(self.position, goal, self.cfg["tolerance"]):
            self.check()
            if monotonic() - begin > self.cfg["leg_timeout"]:
                raise RuntimeError("Тайм-аут ділянки")
            tick = perf_counter()
            margin = self.cfg["margin"]
            solid = self.grid.planning_obstacles(self.position, margin)
            mask = self.grid.blocked(margin, solid)
            cells = [self.grid.cell(p) for p in [self.position] + route]
            start = self.start_cell(mask)
            # Короткий перехід має бути частиною плану і залишатися безпечним.
            if route and route[0] == entry == self.grid.point(start):
                cells[0] = start
            if route and not all(clear(mask, a, b) for a, b in pairwise(cells)):
                self.command()
                self.event("Блокування шляху, нульова команда")
                route = []
                self.metrics["replans"] += 1
                waiting = monotonic()
                self.step(0.5)
                self.wait_for(
                    lambda: self.measured_speed < 0.07,
                    self.cfg["plan_timeout"],
                    "Тайм-аут гальмування",
                    monitor=True,
                )
                self.event(f"Зупинка за одометрією {self.measured_speed:.3f} м/с")
                continue
            if not route:
                entry = self.grid.point(start) if start != cells[0] else None
                planning_mask = self.grid.blocked(
                    margin + self.cfg["tracking_reserve"], solid
                )
                # Біля старту або цілі може вистачати лише основного відступу.
                for i, j in (start, self.grid.cell(goal)):
                    if not (0 <= j < mask.shape[0] and 0 <= i < mask.shape[1]):
                        continue
                    if planning_mask[j, i] and not mask[j, i]:
                        radius = math.ceil(self.cfg["margin"] / self.grid.resolution)
                        region = np.s_[
                            max(0, j - radius) : j + radius + 1,
                            max(0, i - radius) : i + radius + 1,
                        ]
                        planning_mask[region] = mask[region]
                route = self.plan(mask, goal, mode, tick, planning_mask)
                if not route:
                    self.command()
                    if monotonic() - waiting <= self.cfg["plan_timeout"]:
                        self.step(0.25)
                        continue
                    route = self.plan_within_tolerance(mask, goal, mode)
                    if not route:
                        raise RuntimeError("Немає шляху")
            while len(route) > 1:
                distance = math.dist(self.position, route[0])
                limit = self.cfg["path_tolerance"]
                if distance > limit or not clear(
                    mask, self.grid.cell(self.position), self.grid.cell(route[1])
                ):
                    break
                route.pop(0)
            if insert in ("auto", "manual") or (
                insert == "dynamic"
                and math.dist(self.position, self.cfg["start"]) >= 0.3
            ):
                added = self.add_block(route, insert == "manual")
                if added:
                    insert = False
                elif added is False:
                    self.step()
                    continue
            self.command(velocity(self.position, route[0], self.cfg["speed"]))
            self.step()
        self.command()
        self.metrics["errors_m"].append(math.dist(self.position, goal))
        self.event(
            f"Точку досягнуто, похибка {self.metrics['errors_m'][-1]:.4f} м, "
            f"відлік одометрії {self.stamps['odom']:.9f}"
        )
        self.step(0.2)

    def fly(self, scenario, mode, manual=False):
        self.wait_for(
            lambda: len(self.stamps) == 4
            and self.transform_age() < self.cfg["data_timeout"]
            and all(c.service_is_ready() for c in self.commands.values()),
            self.cfg["ready_timeout"],
            "Стенд не готовий",
        )
        self.event("Готові odom, scan, map, TF та сервіси SITL")
        if scenario == "ready":
            return
        origin, ground = self.position, self.z
        self.goals = [
            (origin[0] - dx, origin[1] - dy) for dx, dy in self.cfg["offsets"]
        ]
        self.blocks = (
            [(*self.cfg["obstacle"], 0.6)] if scenario in ("static", "combined") else []
        )
        if self.blocks:
            self.event(f"Статична перешкода до зльоту: {self.cfg['obstacle']}")
        end = monotonic() + self.cfg["arm_timeout"]
        while True:
            try:
                self.call("guided")
                self.call("arm")
                break
            except RuntimeError:
                if monotonic() > end:
                    raise
                self.step(1)
        self.flying = True
        self.wait_for(
            lambda: self.armed, self.cfg["state_timeout"], "Немає підтвердження arm"
        )
        self.started = monotonic()
        self.check()
        self.call("takeoff")
        self.wait_for(
            lambda: self.z - ground >= self.cfg["height"] - 0.12,
            self.cfg["takeoff_timeout"],
            "Тайм-аут зльоту",
            monitor=True,
        )
        for index, goal in enumerate(self.goals):
            insert = None
            if (
                scenario in ("dynamic", "combined")
                and (index >= 1 or scenario == "dynamic")
                and self.spawn_replans is None
            ):
                insert = (
                    "dynamic"
                    if scenario == "dynamic"
                    else ("manual" if manual else "auto")
                )
            self.leg(goal, mode, insert)
        self.land()
        self.metrics["duration_s"] = monotonic() - self.started
        if scenario in ("dynamic", "combined") and (
            self.spawn_replans is None or self.metrics["replans"] <= self.spawn_replans
        ):
            raise RuntimeError(
                "Не зафіксовано перебудови після появи динамічної перешкоди"
            )

    def land(self):
        self.command()
        self.call("land")
        self.wait_for(
            lambda: not self.armed, self.cfg["land_timeout"], "Тайм-аут посадки"
        )
        self.flying = False
        self.event("Посадку завершено")


def execute(folder, scenario, mode, config, manual=False):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Mission(folder, config)
    ok = False
    try:
        node.fly(scenario, mode, manual)
        ok = True
    except (RuntimeError, KeyboardInterrupt, subprocess.SubprocessError) as error:
        node.event(f"Помилка: {error}")
        if node.flying and rclpy.ok():
            try:
                node.land()
            except RuntimeError as landing:
                node.event(str(landing))
    finally:
        node.telemetry.close()
        np.save(folder / "map.npy", node.grid.values)
        (folder / "paths.json").write_text(json.dumps(node.route_log))
        (folder / "result.json").write_text(
            json.dumps(
                dict(scenario=scenario, smoothing=mode, success=ok, **node.metrics),
                indent=2,
            )
        )
        node.destroy_node()
        rclpy.try_shutdown()
    return 0 if ok else 1
