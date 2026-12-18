"""ROS wrapper around the path trackers. Same 20 Hz publish loop as the Lab 8 controller.

    ros2 run eye_control controller_node --ros-args -p controller:=feedback_lin

Subscribes   /plan (Path)        path in `world` from the planner. Empty = stop.
             /eye/plan_goal (PoseStamped) original goal associated with each stamped /plan
             /goal (PoseStamped) requested goal in `world`
             /state (Odometry)   pose in `world` from the EKF, stamped at odometry time
             /eye/last_absolute_fix (TimeReference) camera capture time accepted by the EKF
             /scan (LaserScan)   for the slow-down / stop in front of obstacles. The stop is
                                 `stop_distance`, or `goal_stop_distance` within
                                 `slow_distance` of the goal (safety.stop_distance_for)
Publishes    /cmd_vel (Twist)    rate-limited tracking commands, immediate zero on loss of authority
             /replan_request (PoseArray in `world`)
                                 sent after a recovery: the LiDAR hits the robot was stuck
                                 in front of. The planner keeps out of them and replans.

The robot stops on stale sensors, stale absolute localization, excessive pose uncertainty,
a missing route or a route endpoint.
If the LiDAR stop holds it still for a few seconds it backs away and asks for
a new path (recovery.py), except within `slow_distance` of the goal.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan, TimeReference

from eye_control.controllers import CONTROLLERS, Limits
from eye_control.recovery import Recovery, RecoveryParams
from eye_control.safety import (CommandLimiter, lidar_points, localization_scale, scan_clearances,
                                near_goal, speed_scale, stop_distance_for)

CONTROL_PERIOD = 0.05              # s
PLANAR = (0, 1, 5)


def seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


class ControllerNode(Node):

    def __init__(self):
        super().__init__('controller_node')
        name = self.declare_parameter('controller', 'pure_pursuit').value
        v_cruise = self.declare_parameter('v_cruise', 0.18).value
        self.use_lidar = self.declare_parameter('use_lidar', True).value
        self.stop_dist = self.declare_parameter('stop_distance', 0.20).value
        self.slow_dist = self.declare_parameter('slow_distance', 0.50).value
        self.goal_stop_dist = self.declare_parameter('goal_stop_distance', 0.12).value
        self.laser = tuple(self.declare_parameter(p, 0.0).value
                           for p in ('laser_x', 'laser_y', 'laser_yaw'))
        self.pose_timeout = self.declare_parameter('state_timeout', 0.5).value
        self.scan_timeout = self.declare_parameter('scan_timeout', 0.5).value
        self.fix_timeout = self.declare_parameter('absolute_fix_timeout', 4.0).value
        self.future_tolerance = self.declare_parameter('future_stamp_tolerance', 0.05).value
        self.uncertainty = {
            'xy_slow': self.declare_parameter('position_std_slow', 0.05).value,
            'xy_stop': self.declare_parameter('position_std_stop', 0.15).value,
            'yaw_slow': self.declare_parameter('yaw_std_slow', math.radians(10.0)).value,
            'yaw_stop': self.declare_parameter('yaw_std_stop', math.radians(30.0)).value,
        }
        for lo, hi in (('xy_slow', 'xy_stop'), ('yaw_slow', 'yaw_stop')):
            if not 0.0 <= self.uncertainty[lo] < self.uncertainty[hi] < math.inf:
                raise ValueError(f'Invalid localization uncertainty thresholds: {lo}, {hi}')
        if not all(math.isfinite(p) for p in self.laser):
            raise ValueError('Laser placement must be finite')
        if (not all(0.0 < timeout < math.inf for timeout in
                    (self.pose_timeout, self.scan_timeout, self.fix_timeout)) or
                not 0.0 <= self.future_tolerance < math.inf or
                not 0.0 < self.stop_dist < self.slow_dist < math.inf or
                not 0.0 < self.goal_stop_dist <= self.stop_dist):
            raise ValueError('Invalid freshness or LiDAR distance thresholds')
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
        self.pose_time = None
        self.pose_stamp = 0.0
        self.loc_scale = 0.0
        self.fix_stamp = 0.0
        self.fix_pending = None
        self.fix_paused = False
        self.scan = None
        self.scan_time = None
        self.scan_stamp = 0.0
        self.scale = 1.0
        self.rear = 0.0
        self.goal = None
        self.goal_stamp = 0.0
        self.latest_goal_stamp = 0.0
        self.goal_reached = False
        self.endpoint = None
        self.plan_stamp = 0.0
        self.plan_before = 0.0
        self.plan_points = []
        self.plan_goal = None
        self.active_plan = None
        self.route_done = False

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.replan_pub = self.create_publisher(PoseArray, '/replan_request', 10)
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.create_subscription(PoseStamped, '/eye/plan_goal', self.on_plan_goal, 10)
        self.create_subscription(PoseStamped, '/goal', self.on_goal, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(TimeReference, '/eye/last_absolute_fix', self.on_fix_stamp, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(CONTROL_PERIOD, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"controller '{name}', cruise {self.ctrl.v_cruise} m/s, limits "
                               f"v {lim.v_max} m/s, w {lim.w_max} rad/s, a {lim.a_max} m/s^2, "
                               f"recovery {'on' if self.recovery else 'off'}")

    def on_plan(self, msg):
        stamp = seconds(msg.header.stamp)
        if stamp < self.plan_stamp:
            return
        self.plan_stamp = stamp
        points = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.plan_points = (points if msg.header.frame_id in ('', 'world') and points and
                            np.isfinite(points).all() else [])
        self.authorize_plan()

    def on_plan_goal(self, msg):
        stamp = seconds(msg.header.stamp)
        if (msg.header.frame_id not in ('', 'world') or stamp < self.plan_stamp or
                (self.plan_goal is not None and stamp < self.plan_goal[0])):
            return
        point = np.array([msg.pose.position.x, msg.pose.position.y])
        self.plan_goal = (stamp, point)
        self.authorize_plan()

    def on_goal(self, msg):
        stamp = seconds(msg.header.stamp)
        if 0.0 < stamp < self.latest_goal_stamp:
            return
        self.latest_goal_stamp = max(stamp, self.latest_goal_stamp)
        self.goal_stamp = stamp
        point = np.array([msg.pose.position.x, msg.pose.position.y])
        self.goal = (point if msg.header.frame_id in ('', 'world') and
                     np.isfinite(point).all() else None)
        self.goal_reached = False
        if self.goal is None:
            self.plan_before = max(self.plan_before, self.ros_now())
        if (self.goal is None or (self.plan_goal is not None and
                                 self.plan_goal[0] == self.plan_stamp and
                                 not np.array_equal(self.goal, self.plan_goal[1]))):
            # Discard the previous route, even if a later click returns to the old coordinates.
            self.plan_points = []
        self.authorize_plan()

    def authorize_plan(self):
        # /goal, /plan and its companion are delivered on different topics. Check all three
        # before using a route, and keep a new route pending if its companion or click is late.
        eligible = (self.plan_points and self.goal is not None and self.plan_goal is not None and
                    self.plan_stamp == self.plan_goal[0] and
                    self.plan_stamp >= max(self.goal_stamp, self.plan_before) and
                    np.array_equal(self.goal, self.plan_goal[1]))
        points = self.plan_points if eligible else None
        if points is self.active_plan:
            return
        self.active_plan = points
        self.ctrl.set_path(points)
        self.endpoint = np.array(points[-1]) if points else None
        self.route_done = False
        if self.recovery is not None:
            self.recovery.new_path()

    def source_fresh(self, stamp, ros_now, timeout):
        return stamp > 0.0 and -self.future_tolerance <= ros_now - stamp < timeout

    def ros_now(self):
        return seconds(self.get_clock().now().to_msg())

    def on_fix_stamp(self, msg):
        stamp = seconds(msg.time_ref)
        effective = seconds(msg.header.stamp)
        now = self.ros_now()
        if (stamp <= self.fix_stamp or not self.source_fresh(stamp, now, self.fix_timeout) or
                not self.source_fresh(effective, now, self.fix_timeout) or stamp > effective):
            return
        if effective <= self.pose_stamp:
            self.fix_stamp = stamp
        elif self.fix_pending is None or stamp > self.fix_pending[1]:
            self.fix_pending = (effective, stamp)

    def on_state(self, msg):
        stamp = seconds(msg.header.stamp)
        if stamp <= self.pose_stamp or not self.source_fresh(stamp, self.ros_now(), self.pose_timeout):
            return
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, yaw])
        cov = np.asarray(msg.pose.covariance).reshape(6, 6)[np.ix_(PLANAR, PLANAR)]
        self.loc_scale = localization_scale(cov, **self.uncertainty)
        self.pose_stamp = stamp
        self.pose_time = time.monotonic()
        if self.fix_pending is not None and self.fix_pending[0] <= stamp:
            self.fix_stamp = max(self.fix_stamp, self.fix_pending[1])
            self.fix_pending = None

    def on_scan(self, msg):
        if not self.use_lidar:
            return
        stamp = seconds(msg.header.stamp)
        if stamp <= self.scan_stamp or not self.source_fresh(stamp, self.ros_now(), self.scan_timeout):
            return
        self.scan_stamp = stamp
        front, rear = scan_clearances(msg.ranges, range_min=msg.range_min, range_max=msg.range_max,
                                     angle_min=msg.angle_min, angle_increment=msg.angle_increment,
                                     laser=self.laser, stop_distance=self.stop_dist)
        if front is None:
            self.scan_time = None
            return
        self.scan = msg
        self.scan_time = time.monotonic()
        stop = stop_distance_for(None if self.pose is None else self.pose[:2], self.goal,
                                 self.endpoint, self.stop_dist, self.goal_stop_dist,
                                 self.slow_dist)
        self.scale = speed_scale(front, stop, self.slow_dist)
        self.rear = rear if rear is not None else 0.0

    def tick(self):
        cmd = Twist()
        now = time.monotonic()
        ros_now = self.ros_now()
        pose_fresh = (self.pose_time is not None and now - self.pose_time < self.pose_timeout and
                      self.source_fresh(self.pose_stamp, ros_now, self.pose_timeout) and
                      np.isfinite(self.pose).all())
        scan_fresh = (self.scan_time is not None and now - self.scan_time < self.scan_timeout and
                      self.source_fresh(self.scan_stamp, ros_now, self.scan_timeout))
        fix_fresh = self.source_fresh(self.fix_stamp, ros_now, self.fix_timeout)
        # Report the controller's actual decision, including a non-default fix_timeout.
        waiting = (not fix_fresh and not self.goal_reached and not self.route_done
                   and self.ctrl.path is not None)
        if waiting != self.fix_paused:
            self.fix_paused = waiting
            self.get_logger().info('eve:fix_pause' if waiting else 'eve:fix_clear')
        if (self.goal_reached or self.route_done or self.ctrl.path is None or not pose_fresh or
                not fix_fresh or self.loc_scale == 0.0 or (self.use_lidar and not scan_fresh)):
            self.limiter.reset()
            if self.recovery is not None:
                self.recovery.new_path()
        else:
            v, w, done = self.ctrl.compute(self.pose, self.scale)
            if done:
                self.finish_route()
                self.limiter.reset()
            else:
                # Near the goal the thing ahead is what it was sent to: crawl up, don't back off.
                if self.recovery is not None and near_goal(
                        self.pose[:2], self.goal, self.endpoint, self.slow_dist):
                    self.recovery.new_path()
                elif self.recovery is not None:
                    override, replan = self.recovery.step(now, self.pose, self.ctrl.progress,
                                                          self.scale, self.rear)
                    if override is not None:
                        v, w = override
                    if replan:
                        self.request_replan()
                cmd.linear.x, cmd.angular.z = self.limiter(
                    v * self.loc_scale, w * self.loc_scale, CONTROL_PERIOD,
                    forward_allowed=self.scale > 0.0,
                    reverse_allowed=self.recovery is None or self.rear > self.recovery.p.rear_stop,
                )
        self.cmd_pub.publish(cmd)

    def finish_route(self):
        if self.route_done:
            return
        if self.goal is not None and np.linalg.norm(self.endpoint - self.goal) < 1e-6:
            if np.linalg.norm(self.pose[:2] - self.goal) < self.ctrl.lim.goal_tol:
                if not self.goal_reached:
                    self.get_logger().info('goal reached')
                    self.goal_reached = True
                self.route_done = True
        elif self.goal is not None:
            self.get_logger().info('partial route completed; awaiting a route to the goal')
            self.route_done = True

    def request_replan(self):
        msg = PoseArray()
        msg.header.frame_id = 'world'
        msg.header.stamp = self.get_clock().now().to_msg()
        if self.scan is not None:
            points = lidar_points(self.scan.ranges, self.pose, range_min=self.scan.range_min,
                                  range_max=self.scan.range_max, angle_min=self.scan.angle_min,
                                  angle_increment=self.scan.angle_increment, laser=self.laser)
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
