import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import rclpy
from geometry_msgs.msg import Twist
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.laserscan_pb2 import LaserScan
from std_srvs.srv import Trigger
from pymavlink import mavutil
from course38.bridge import Simulator


class BridgeTests(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.fake = Mock()
        self.fake.message_hooks = []
        self.fake.recv_match.return_value = SimpleNamespace(
            command=mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, result=0
        )
        self.conn = patch(
            "course38.bridge.mavutil.mavlink_connection", return_value=self.fake
        )
        self.conn.start()
        self.node = Simulator()

    def tearDown(self):
        self.node.destroy_node()
        self.conn.stop()
        rclpy.shutdown()

    def test_velocity_frames(self):
        velocity = Twist()
        velocity.linear.x, velocity.linear.y = -0.2, 0.4
        self.node.velocity(velocity)
        values = self.fake.mav.set_position_target_local_ned_send.call_args.args
        self.assertEqual(values[8:11], (0.4, -0.2, 0.0))

    def test_guided_requires_mode(self):
        self.fake.recv_match.side_effect = [
            SimpleNamespace(command=176, result=0),
            SimpleNamespace(custom_mode=0),
        ]
        reply = self.node.command_callback("guided")(
            Trigger.Request(), Trigger.Response()
        )
        self.assertFalse(reply.success)

    def test_takeoff_acceptance(self):
        self.fake.recv_match.return_value = SimpleNamespace(command=22, result=0)
        reply = self.node.command_callback("takeoff")(
            Trigger.Request(), Trigger.Response()
        )
        self.assertTrue(reply.success)

    def test_configured_command_timeouts(self):
        self.node.timeouts.update(ack_poll=0.15, mode_heartbeat=1.25)
        self.fake.recv_match.reset_mock()
        self.fake.recv_match.side_effect = [
            SimpleNamespace(command=176, result=0),
            SimpleNamespace(custom_mode=4),
        ]
        reply = self.node.command_callback("guided")(Trigger.Request(), Trigger.Response())
        self.assertTrue(reply.success)
        calls = self.fake.recv_match.call_args_list
        self.assertEqual([c.kwargs["timeout"] for c in calls], [0.15, 1.25])

    def test_sensor_messages(self):
        odom = Odometry()
        odom.pose.orientation.w = 1.0
        odom.header.stamp.sec = 1
        self.node.on_odom(odom)
        scan = LaserScan(
            angle_min=-0.2,
            angle_step=0.1,
            angle_max=0.2,
            count=5,
            range_min=0.1,
            range_max=10.0,
            ranges=[2.0] * 5,
        )
        scan.header.stamp.sec = 1
        odom.header.stamp.sec = 2
        odom.pose.position.x = 1
        self.node.on_odom(odom)
        with patch.object(
            self.node.grid, "match_scan", return_value=(0.1, 0.0)
        ) as match:
            for _ in range(3):
                self.node.on_scan(scan)
                self.assertEqual(match.call_args.args[0], (0.0, 0.0))
        self.assertTrue((self.node.grid.values == 100).any())

    def test_heartbeat(self):
        self.fake.mav.command_long_send.assert_called_once_with(
            1, 1, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
            mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT, 200_000, 0, 0, 0, 0, 0
        )
        self.node.state = Mock()
        self.fake.recv_msg.return_value = None
        self.node.poll()
        self.node.state.publish.assert_not_called()
        hook, = self.fake.message_hooks
        for mode in (128, 0):
            msg = Mock(base_mode=mode)
            msg.get_type.return_value = "HEARTBEAT"
            hook(self.fake, msg)
            self.assertEqual(self.node.state.publish.call_args.args[0].data, bool(mode))
        self.fake.mav.heartbeat_send.assert_called_once()
