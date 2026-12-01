"""ROS wrapper around the path trackers. Same 20 Hz publish loop as the Lab 8 controller.

    ros2 run eye_control controller_node --ros-args -p controller:=feedback_lin

Subscribes   /plan (Path)        path in `world` from the planner. Empty = stop.
             /state (Odometry)   pose in `world` from the EKF
             /scan (LaserScan)   for the slow-down / stop in front of obstacles
Publishes    /cmd_vel (Twist)    never above the speed and acceleration limits
             /replan_request (PoseArray in `world`)
                                 sent after a recovery: the LiDAR hits the robot was stuck
                                 in front of. The planner keeps out of them and replans.

The robot stops if the pose or required LiDAR gets stale, if there is no path, or at the goal.
If the LiDAR stop holds it still for a few seconds it backs away and asks for
a new path (recovery.py).
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan

from eye_control.controllers import CONTROLLERS, Limits
from eye_control.recovery import Recovery, RecoveryParams
from eye_control.safety import (CommandLimiter, beam_angles, clearance, forward_clearance,
                                lidar_points, speed_scale)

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
        default = Limits()
        lim = Limits(**{k: float(self.declare_parameter(k, getattr(default, k)).value)
                        for k in ('v_max', 'w_max', 'a_max', 'alpha_max', 'v_reverse')})
        use_recovery = self.declare_parameter('recovery', True).value
        stuck_time = self.declare_parameter('stuck_time', RecoveryParams.stuck_time).value
        back_distance = self.declare_parameter('back_distance', RecoveryParams.back_distance).value

        self.ctrl = CONTROLLERS[name](v_cruise=min(v_cruise, lim.v_max), limits=lim)
        self.limiter = CommandLimiter(lim)
        self.recovery = Recovery(RecoveryParams(
            stuck_time=stuck_time, back_distance=back_distance,
            back_speed=min(RecoveryParams.back_speed, lim.v_reverse))) if use_recovery else None
        self.pose = None
        self.pose_time = 0.0
        self.scan = None
        self.scan_time = None
        self.scan_timeout = self.declare_parameter('scan_timeout', 0.5).value
        self.scale = 1.0
        self.rear = math.inf
        self.arrived = False

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.replan_pub = self.create_publisher(PoseArray, '/replan_request', 10)
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(CONTROL_PERIOD, self.tick)
        self.get_logger().info(f"controller '{name}', cruise {self.ctrl.v_cruise} m/s, limits "
                               f"v {lim.v_max} m/s, w {lim.w_max} rad/s, a {lim.a_max} m/s^2, "
                               f"recovery {'on' if self.recovery else 'off'}")

    def on_plan(self, msg):
        self.ctrl.set_path([(p.pose.position.x, p.pose.position.y) for p in msg.poses])
        if self.recovery is not None:
            self.recovery.new_path()
        self.arrived = False

    def on_state(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, yaw])
        self.pose_time = time.monotonic()

    def on_scan(self, msg):
        if not self.use_lidar:
            return
        if (not msg.ranges or not math.isfinite(msg.angle_min) or
                not math.isfinite(msg.angle_increment) or not msg.angle_increment):
            self.scan_time = None
            return
        ranges = np.asarray(msg.ranges, dtype=float)
        angles = np.abs(beam_angles(len(ranges), msg.angle_min, msg.angle_increment))
        valid = np.isposinf(ranges) | (np.isfinite(ranges) & (ranges >= msg.range_min))
        cone = math.radians(30)
        if not np.any(valid & (angles <= cone)):
            self.scan_time = None
            return
        self.scan = msg
        self.scan_time = time.monotonic()
        geometry = dict(range_min=msg.range_min, angle_min=msg.angle_min,
                        angle_increment=msg.angle_increment)
        self.scale = speed_scale(forward_clearance(msg.ranges, **geometry),
                                 self.stop_dist, self.slow_dist)
        rear_seen = np.any(valid & (angles >= math.pi - cone))
        self.rear = clearance(msg.ranges, math.pi, **geometry) if rear_seen else 0.0

    def tick(self):
        v = w = 0.0                                     # zeros = stop
        now = time.monotonic()
        pose_fresh = self.pose is not None and now - self.pose_time < STATE_TIMEOUT
        scan_fresh = self.scan_time is not None and now - self.scan_time < self.scan_timeout
        if pose_fresh and (scan_fresh or not self.use_lidar) and self.ctrl.path is not None:
            v, w, done = self.ctrl.compute(self.pose, self.scale)
            if done:
                if not self.arrived:
                    self.arrived = True
                    self.get_logger().info('goal reached')
            elif self.recovery is not None:
                override, replan = self.recovery.step(time.monotonic(), self.pose,
                                                      self.ctrl.progress, self.scale, self.rear)
                if override is not None:
                    v, w = override
                if replan:
                    self.request_replan()
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = self.limiter(v, w, CONTROL_PERIOD)
        self.cmd_pub.publish(cmd)

    def request_replan(self):
        msg = PoseArray()
        msg.header.frame_id = 'world'
        msg.header.stamp = self.get_clock().now().to_msg()
        if self.scan is not None:
            points = lidar_points(self.scan.ranges, self.pose, range_min=self.scan.range_min,
                                  angle_min=self.scan.angle_min,
                                  angle_increment=self.scan.angle_increment)
            for x, y in points:
                pose = Pose()
                pose.position.x, pose.position.y = float(x), float(y)
                pose.orientation.w = 1.0
                msg.poses.append(pose)
        self.replan_pub.publish(msg)
        self.get_logger().warn(f'stuck: backed off, asking for a new path '
                               f'({len(msg.poses)} LiDAR points to avoid)')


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
