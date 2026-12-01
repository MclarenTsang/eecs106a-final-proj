"""ROS wrapper around the EKF.

Subscribes   /odom (Odometry)                               wheel odometry, 30 Hz
             /eye/robot_fix (PoseWithCovarianceStamped)     camera fix, stamped at capture time
             /scan (LaserScan)                              matched to /lidar_map: a second fix
             /lidar_map (OccupancyGrid in `world`)          the planner's LiDAR layer, stamped with
                                                            the last scan added to it
Publishes    /state (Odometry in `world`)                   one message per /odom message
             TF world -> odom                               so RViz and tf lookups line up

Nothing is published until the first fix arrives: before that the robot does
not know where it is in the world.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

from eye_estimation.ekf import PoseEKF, odom_delta
from eye_estimation.scan_match import match, occupied_points

XYYAW = (0, 1, 5)                  # rows of the 6x6 ROS covariance we use
OCCUPIED_ABOVE = 70                # percent in /lidar_map: costmap.py's log(0.7 / 0.3)


def seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_of(pose):
    return np.array([pose.position.x, pose.position.y, yaw_of(pose.orientation)])


class EkfNode(Node):

    def __init__(self):
        super().__init__('ekf_node')
        self.ekf = PoseEKF(k_d=self.declare_parameter('k_d', 0.03).value,
                           k_th=self.declare_parameter('k_th', 0.05).value,
                           reset_after=self.declare_parameter('reset_after', 1.0).value)
        self.scan_matching = self.declare_parameter('scan_matching', True).value
        self.prev_odom = None
        self.gated = 0
        self.maps = []             # the last two /lidar_map messages: (stamp, points, resolution)

        self.state_pub = self.create_publisher(Odometry, '/state', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/eye/robot_fix', self.on_fix, 10)
        self.create_subscription(OccupancyGrid, '/lidar_map', self.on_map, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)

    def on_odom(self, msg):
        odom = pose_of(msg.pose.pose)
        if self.prev_odom is not None and self.ekf.ready:
            stamp = seconds(msg.header.stamp)
            self.ekf.predict(odom_delta(self.prev_odom, odom), stamp)
        self.prev_odom = odom
        if self.ekf.ready:
            self.publish(msg, odom)

    def on_fix(self, msg):
        z = pose_of(msg.pose.pose)
        full = np.array(msg.pose.covariance).reshape(6, 6)
        R = full[np.ix_(XYYAW, XYYAW)]
        stamp = seconds(msg.header.stamp)
        if not self.ekf.ready:
            self.ekf.reset(z, R)
            self.get_logger().info(f'first fix: ({z[0]:.2f}, {z[1]:.2f}, {math.degrees(z[2]):.0f} deg)')
        else:
            late, resets, before = self.ekf.late, self.ekf.resets, self.ekf.x.copy()
            if self.ekf.update(z, R, stamp):
                if self.ekf.resets > resets:
                    self.get_logger().warn(
                        f'lost: every fix gated out for {self.ekf.reset_after:g} s, reset to the '
                        f'latest fix, {math.hypot(*(z[:2] - before[:2])):.2f} m from the estimate')
                return
            if self.ekf.late > late:
                self.get_logger().warn(f'{self.ekf.late} fixes older than the odometry history so far',
                                       throttle_duration_sec=5.0)
            else:
                self.gated += 1
                self.get_logger().warn(f'{self.gated} fixes gated out so far',
                                       throttle_duration_sec=5.0)

    def on_map(self, msg):
        data = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        points = occupied_points(data > OCCUPIED_ABOVE, msg.info.resolution,
                                 (msg.info.origin.position.x, msg.info.origin.position.y))
        self.maps = self.maps[-1:] + [(seconds(msg.header.stamp), points, msg.info.resolution)]

    def on_scan(self, msg):
        """Match the scan to the map as it was before this scan was added to it, and fuse the result.

        The planner stamps each map with the last scan in it, so only a map from before this scan
        counts: matching a scan to a map that contains it would only agree with itself.
        """
        stamp = seconds(msg.header.stamp)
        before = [m for m in self.maps if m[0] < stamp]
        start = self.ekf.state_at(stamp) if self.scan_matching and self.ekf.ready and before else None
        if start is None:
            return
        _, points, resolution = before[-1]
        pose, cov, _ = match(msg.ranges, start[0], points, resolution, msg.range_min, msg.angle_min,
                             msg.angle_increment)
        if pose is not None and not self.ekf.update(pose, cov, stamp, allow_reset=False):
            self.get_logger().info('scan match gated out', throttle_duration_sec=5.0)

    def publish(self, odom_msg, odom):
        x, y, th = map(float, self.ekf.x)
        msg = Odometry()
        msg.header.stamp = odom_msg.header.stamp
        msg.header.frame_id = 'world'
        msg.child_frame_id = odom_msg.child_frame_id
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        cov = np.zeros((6, 6))
        cov[np.ix_(XYYAW, XYYAW)] = self.ekf.P
        msg.pose.covariance = cov.ravel().tolist()
        msg.twist = odom_msg.twist
        self.state_pub.publish(msg)

        # world -> odom is whatever makes world -> odom -> base agree with the estimate.
        dth = th - odom[2]
        c, s = math.cos(dth), math.sin(dth)
        tf = TransformStamped()
        tf.header.stamp = odom_msg.header.stamp
        tf.header.frame_id, tf.child_frame_id = 'world', odom_msg.header.frame_id
        tf.transform.translation.x = x - (c * odom[0] - s * odom[1])
        tf.transform.translation.y = y - (s * odom[0] + c * odom[1])
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(dth / 2), math.cos(dth / 2)
        self.tf.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(EkfNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
