"""ROS wrapper around the head tracker.

Subscribes   /state (Odometry)              where the EKF thinks the robot is
             /eye/camera_pose (PoseStamped) where the camera is (position is all that is used)
Publishes    /eye/head_cmd (Float64)        pan in rad, relative to Reachy's base facing, 10 Hz

Until the first /state arrives there is no estimate to point at, so the head
sweeps side to side until the camera catches a tag.

In the simulator, start sim_node with eye_mode:=commanded so it obeys this
node instead of its built-in tracker.
"""
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64

from eye_estimation.head_tracker import pan_command, search_pan


class HeadTrackerNode(Node):

    def __init__(self):
        super().__init__('head_tracker_node')
        # TODO(C) read this from the calibration instead of a parameter.
        self.base_facing = self.declare_parameter('base_facing', math.pi / 2).value
        self.deadband = math.radians(self.declare_parameter('deadband_deg', 15.0).value)
        self.limit = math.radians(self.declare_parameter('pan_limit_deg', 155.0).value)
        self.camera_xy = self.robot_xy = None
        self.cmd = 0.0
        self.t0 = time.monotonic()

        self.pub = self.create_publisher(Float64, '/eye/head_cmd', 10)
        self.create_subscription(PoseStamped, '/eye/camera_pose', self.on_camera, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_timer(0.1, self.tick)

    def on_camera(self, msg):
        self.camera_xy = (msg.pose.position.x, msg.pose.position.y)

    def on_state(self, msg):
        if self.robot_xy is None:
            self.get_logger().info('robot found, tracking')
        self.robot_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def tick(self):
        if self.robot_xy is None or self.camera_xy is None:
            self.cmd = search_pan(time.monotonic() - self.t0)
        else:
            self.cmd = pan_command(self.robot_xy, self.camera_xy, self.base_facing, self.cmd,
                                   self.deadband, self.limit)
        self.pub.publish(Float64(data=float(self.cmd)))


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(HeadTrackerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
