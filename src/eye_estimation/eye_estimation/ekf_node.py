"""ROS wrapper around the EKF.

Subscribes   /odom (Odometry)                               wheel odometry, 30 Hz
             /eye/robot_fix (PoseWithCovarianceStamped)     camera fix, stamped at capture time
Publishes    /state (Odometry in `world`)                   one message per /odom message
             TF world -> odom                               so RViz and tf lookups line up

Nothing is published until the first fix arrives: before that the robot does
not know where it is in the world.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from eye_estimation.ekf import PoseEKF, odom_delta

XYYAW = (0, 1, 5)                  # rows of the 6x6 ROS covariance we use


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
        self.prev_odom = None
        self.gated = 0

        self.state_pub = self.create_publisher(Odometry, '/state', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/eye/robot_fix', self.on_fix, 10)

    def on_odom(self, msg):
        odom = pose_of(msg.pose.pose)
        if self.prev_odom is not None and self.ekf.ready:
            stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            self.ekf.predict(odom_delta(self.prev_odom, odom), stamp)
        self.prev_odom = odom
        if self.ekf.ready:
            self.publish(msg, odom)

    def on_fix(self, msg):
        z = pose_of(msg.pose.pose)
        full = np.array(msg.pose.covariance).reshape(6, 6)
        R = full[np.ix_(XYYAW, XYYAW)]
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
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
