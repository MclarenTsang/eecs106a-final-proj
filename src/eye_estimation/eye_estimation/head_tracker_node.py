"""ROS wrapper around the head tracker (the logic is HeadTracker in head_tracker.py).

Subscribes   /state (Odometry)                  where the EKF thinks the robot is, and its twist
             /eye/camera_pose (PoseStamped)     where the camera is and which way it points
             /eye/robot_fix (PoseWithCovarianceStamped)  only to know when the last fix arrived
Publishes    /eye/head_cmd (Float64)            pan in rad, relative to Reachy's base facing, 10 Hz

Parameters   base_facing      starting value for the direction Reachy's base faces in W (rad); the
                             tracker re-estimates it from /eye/camera_pose once steady
             deadband_deg, pan_limit_deg
             tags_file        path to tags.yaml, the same file perception_node loads; its anchors
                             are kept in view. Empty: no anchor keeping.
             view_width_deg   horizontal field of view the anchors and the robot are kept inside

Until the first /state arrives there is no estimate to point at, so the head
sweeps side to side until the camera catches a tag. If the robot is then lost
for a second the head sweeps around the latest predicted bearing.

In the simulator, start sim_node with eye_mode:=commanded so it obeys this
node instead of its built-in tracker.
"""
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64

from eye_estimation.head_tracker import HeadTracker, load_anchors


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class HeadTrackerNode(Node):

    def __init__(self):
        super().__init__('head_tracker_node')
        tags_file = self.declare_parameter('tags_file', '').value
        self.tracker = HeadTracker(
            base_facing=self.declare_parameter('base_facing', math.pi / 2).value,
            deadband=math.radians(self.declare_parameter('deadband_deg', 15.0).value),
            limit=math.radians(self.declare_parameter('pan_limit_deg', 155.0).value),
            anchors=load_anchors(tags_file) if tags_file else (),
            view=math.radians(self.declare_parameter('view_width_deg', 75.0).value),
            t0=time.monotonic())
        self.camera_xy = self.robot = None
        self.v = 0.0

        self.pub = self.create_publisher(Float64, '/eye/head_cmd', 10)
        self.create_subscription(PoseStamped, '/eye/camera_pose', self.on_camera, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/eye/robot_fix', self.on_fix, 10)
        self.create_timer(0.1, self.tick)

    def on_camera(self, msg):
        self.camera_xy = (msg.pose.position.x, msg.pose.position.y)
        self.tracker.on_camera(time.monotonic(), yaw_of(msg.pose.orientation))

    def on_state(self, msg):
        if self.robot is None:
            self.get_logger().info('robot found, tracking')
        pose = msg.pose.pose
        self.robot = (pose.position.x, pose.position.y, yaw_of(pose.orientation))
        self.v = msg.twist.twist.linear.x

    def on_fix(self, msg):
        self.tracker.on_fix(time.monotonic())

    def tick(self):
        cmd = self.tracker.update(time.monotonic(), self.robot, self.v, self.camera_xy)
        self.pub.publish(Float64(data=float(cmd)))


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(HeadTrackerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
