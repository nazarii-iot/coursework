from collections import deque
import math
import time
from pathlib import Path
import json
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from rclpy.executors import ExternalShutdownException
from gz.transport13 import Node as GzNode
from gz.msgs10.laserscan_pb2 import LaserScan as GzScan
from gz.msgs10.odometry_pb2 import Odometry as GzOdom
from pymavlink import mavutil
from .grid import Grid


class Simulator(Node):
    def __init__(self):
        super().__init__("simulator")
        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "config/mission.json").read_text()
        )
        self.height = cfg["height"]
        self.timeouts = cfg["bridge_timeouts"]
        self.grid = Grid(cfg["resolution"])
        self.odom = self.create_publisher(Odometry, "odom", 2)
        self.scan = self.create_publisher(LaserScan, "scan", 2)
        self.map = self.create_publisher(OccupancyGrid, "map", 1)
        self.state = self.create_publisher(Bool, "armed", 2)
        self.tf = TransformBroadcaster(self)
        self.poses = deque(maxlen=16)
        self.mount = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "base_link", "laser"
        t.transform.translation.z = 0.075077
        t.transform.rotation.w = 1.0
        # Одометрія Gazebo та цілі місії задані в координатах світу.
        origin = TransformStamped()
        origin.header.frame_id, origin.child_frame_id = "map", "odom"
        origin.transform.rotation.w = 1.0
        self.mount.sendTransform([origin, t])
        self.gz = GzNode()
        self.gz.subscribe(GzOdom, "/model/iris/odometry", self.on_odom)
        self.gz.subscribe(GzScan, "/lidar", self.on_scan)
        self.link = mavutil.mavlink_connection("tcp:127.0.0.1:5760", retries=30)
        if not self.link.wait_heartbeat(timeout=self.timeouts["first_heartbeat"]):
            raise RuntimeError("Немає heartbeat SITL")
        # За повільної симуляції 1 с SITL може тривати понад 3 с реального часу.
        cmd = mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL
        self.link.mav.command_long_send(
            1, 1, cmd, 0, mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT, 200_000, 0, 0, 0, 0, 0
        )
        ack = self.link.recv_match(
            type="COMMAND_ACK", blocking=True, timeout=self.timeouts["interval_ack"]
        )
        if not ack or ack.command != cmd or ack.result != mavutil.mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError("SITL не підтвердив частоту heartbeat 5 Гц")
        self.link.message_hooks.append(self.on_mavlink)
        for name in ("guided", "arm", "takeoff", "land"):
            self.create_service(Trigger, name, self.command_callback(name))
        self.create_subscription(Twist, "velocity", self.velocity, 2)
        self.create_timer(0.2, self.poll)

    def poll(self):
        self.link.mav.heartbeat_send(6, 8, 0, 0, 4)
        while self.link.recv_msg() is not None:
            pass

    def on_mavlink(self, link, msg):
        # Обробляємо heartbeat і під час очікування COMMAND_ACK у сервісах.
        if msg.get_type() == "HEARTBEAT":
            self.state.publish(Bool(data=bool(msg.base_mode & 128)))

    def command_callback(self, name):
        def callback(request, response):
            cmd, args = {
                "guided": (176, [1, 4]),
                "land": (176, [1, 9]),
                "arm": (400, [1]),
                "takeoff": (22, [0, 0, 0, 0, 0, 0, self.height]),
            }[name]
            self.link.mav.command_long_send(
                1, 1, cmd, 0, *(args + [0] * (7 - len(args)))
            )
            until = time.monotonic() + self.timeouts["command_ack"]
            while time.monotonic() < until:
                ack = self.link.recv_match(
                    type="COMMAND_ACK", blocking=True, timeout=self.timeouts["ack_poll"]
                )
                if ack and ack.command == cmd:
                    response.success = ack.result in (0, 5)
                    response.message = str(ack.result)
                    if response.success and name in ("guided", "land"):
                        heartbeat = self.link.recv_match(
                            type="HEARTBEAT", blocking=True,
                            timeout=self.timeouts["mode_heartbeat"],
                        )
                        response.success = bool(
                            heartbeat and heartbeat.custom_mode == args[1]
                        )
                    break
            return response

        return callback

    def velocity(self, msg):
        self.link.mav.set_position_target_local_ned_send(
            0,
            1,
            1,
            1,
            3527,
            0,
            0,
            0,
            msg.linear.y,
            msg.linear.x,
            -msg.linear.z,
            0,
            0,
            0,
            0,
            0,
        )

    def on_odom(self, data):
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id, msg.child_frame_id = "odom", "base_link"
        pose = msg.pose.pose
        for key in ("x", "y", "z"):
            setattr(pose.position, key, getattr(data.pose.position, key))
        for key in ("x", "y", "z", "w"):
            setattr(pose.orientation, key, getattr(data.pose.orientation, key))
        self.odom.publish(msg)
        t = TransformStamped()
        t.header, t.child_frame_id = msg.header, msg.child_frame_id
        for key in ("x", "y", "z"):
            setattr(t.transform.translation, key, getattr(pose.position, key))
        t.transform.rotation = pose.orientation
        self.tf.sendTransform(t)
        stamp = data.header.stamp
        self.poses.append((stamp.sec + stamp.nsec * 1e-9, pose))

    def on_scan(self, data):
        scan = LaserScan()
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.header.frame_id = "laser"
        scan.angle_min, scan.angle_max, scan.angle_increment = (
            data.angle_min,
            data.angle_max,
            data.angle_step,
        )
        scan.range_min, scan.range_max, scan.ranges = (
            data.range_min,
            data.range_max,
            list(data.ranges),
        )
        self.scan.publish(scan)
        if not self.poses:
            return
        # Час симулятора спільний для скану й одометрії Gazebo.
        stamp = data.header.stamp
        scan_time = stamp.sec + stamp.nsec * 1e-9
        _, pose = min(self.poses.copy(), key=lambda sample: abs(sample[0] - scan_time))
        p, q = pose.position, pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        ranges = np.array(data.ranges)
        # Одиничний відлік на межі двох поверхонь може потрапити між ними.
        with np.errstate(invalid="ignore"):
            neighbours = np.minimum(
                np.abs(ranges - np.roll(ranges, 1)),
                np.abs(ranges - np.roll(ranges, -1)),
            )
        ranges[neighbours > 0.12 + 0.025 * ranges] = np.nan
        angles = data.angle_min + np.arange(data.count) * data.angle_step
        # Поправка стосується лише поточного скану й не накопичується.
        dx, dy = self.grid.match_scan(
            (p.x, p.y), yaw, angles, ranges, data.range_min, data.range_max
        )
        self.grid.scan(
            (p.x + dx, p.y + dy),
            yaw,
            angles,
            ranges,
            data.range_min,
            data.range_max,
        )
        msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp = "map", scan.header.stamp
        msg.info.resolution = self.grid.resolution
        msg.info.height, msg.info.width = self.grid.values.shape
        msg.info.origin.position.x, msg.info.origin.position.y = map(
            float, self.grid.origin
        )
        msg.info.origin.orientation.w = 1.0
        msg.data.frombytes(self.grid.values.tobytes())
        self.map.publish(msg)


def main():
    rclpy.init()
    node = Simulator()
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
