"""ROS wrapper around the path trackers. Same 20 Hz publish loop as the Lab 8 controller.

    ros2 run eye_control controller_node --ros-args -p controller:=feedback_lin

Subscribes   /plan (Path)        path in `world` from the planner. Empty = stop.
             /state (Odometry)   pose in `world` from the EKF
             /scan (LaserScan)   for the slow-down / stop in front of obstacles
Publishes    /cmd_vel (Twist)

The robot stops if the pose goes stale, if there is no path, or at the goal.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan

from eye_control.controllers import CONTROLLERS
from eye_control.safety import forward_clearance, speed_scale

CONTROL_PERIOD = 0.05              # s
STATE_TIMEOUT = 0.5                # s without a pose before the robot stops


class ControllerNode(Node):

    def __init__(self):
        super().__init__('controller_node')
        name = self.declare_parameter('controller', 'pure_pursuit').value
        v_cruise = self.declare_parameter('v_cruise', 0.18).value
        self.use_lidar = self.declare_parameter('use_lidar', True).value
        self.stop_dist = self.declare_parameter('stop_distance', 0.20).value
        self.slow_dist = self.declare_parameter('slow_distance', 0.50).value

        self.ctrl = CONTROLLERS[name](v_cruise=v_cruise)
        self.pose = None
        self.pose_time = 0.0
        self.scale = 1.0
        self.arrived = False

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(CONTROL_PERIOD, self.tick)
        self.get_logger().info(f"controller '{name}', cruise {v_cruise} m/s")

    def on_plan(self, msg):
        self.ctrl.set_path([(p.pose.position.x, p.pose.position.y) for p in msg.poses])
        self.arrived = False

    def on_state(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, yaw])
        self.pose_time = time.monotonic()

    def on_scan(self, msg):
        if self.use_lidar:
            clearance = forward_clearance(msg.ranges, range_min=msg.range_min)
            self.scale = speed_scale(clearance, self.stop_dist, self.slow_dist)

    def tick(self):
        cmd = Twist()                                   # zeros = stop
        fresh = self.pose is not None and time.monotonic() - self.pose_time < STATE_TIMEOUT
        if fresh and self.ctrl.path is not None:
            v, w, done = self.ctrl.compute(self.pose, self.scale)
            cmd.linear.x, cmd.angular.z = float(v), float(w)
            if done and not self.arrived:
                self.arrived = True
                self.get_logger().info('goal reached')
        self.cmd_pub.publish(cmd)


def main(args=None):
    # No rclpy signal handler, so on Ctrl-C the node is still able to send one last stop.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.cmd_pub.publish(Twist())


if __name__ == '__main__':
    main()
