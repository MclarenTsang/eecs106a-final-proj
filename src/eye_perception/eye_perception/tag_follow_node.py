"""Turn Reachy's head to follow the robot's tag. Bench tests and demos only (see tag_follower.py).

    ros2 launch eye_bringup robot.launch.py ... tag_follow:=true

Subscribes   /image_raw (Image), /camera_info (CameraInfo)    from reachy_bridge_node
             /eye/head_yaw (Vector3Stamped)                    head yaw at each frame's capture
Publishes    /eye/head_cmd (Float64)                           pan, rad, relative to Reachy's base

Needs no floor anchor and no EKF. Aims a little ahead of a moving tag and sweeps to find it
when it's lost (see tag_follower.py). Do not run it together with head_tracker_node: both
publish /eye/head_cmd.

Parameters   tags_file        tags.yaml: robot tag ids and dictionary
             pan_range_deg    how far either side of the starting direction it may turn (75)
             deadband_deg     misses smaller than this are ignored (3)
             max_step_deg     largest turn per frame (15)
             lead             s ahead of a moving tag to aim (0.3)
             lost_after       s without the tag before it starts to sweep (1.0)
             max_frame_age    s; older frames are skipped (1.0)
"""
import math
import time

import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import Vector3Stamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64

from eye_perception.tag_detector import Detector
from eye_perception.tag_follower import TagFollower, tag_column


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class TagFollowNode(Node):

    def __init__(self):
        super().__init__('tag_follow_node')
        path = self.declare_parameter('tags_file', '').value
        if not path:
            raise RuntimeError('set the tags_file parameter to the path of tags.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        self.robot_ids = {int(i) for i in cfg['robot_tags']}
        self.detector = Detector(cfg['dictionary'])
        self.follower = TagFollower(
            pan_range=math.radians(self.declare_parameter('pan_range_deg', 75.0).value),
            deadband=math.radians(self.declare_parameter('deadband_deg', 3.0).value),
            max_step=math.radians(self.declare_parameter('max_step_deg', 15.0).value),
            lead=self.declare_parameter('lead', 0.3).value,
            lost_after=self.declare_parameter('lost_after', 1.0).value)
        self.max_age = self.declare_parameter('max_frame_age', 1.0).value
        self.bridge = CvBridge()
        self.K = None
        self.yaws = {}              # frame stamp -> head yaw at capture
        self.seen = self.frames = 0

        self.pub = self.create_publisher(Float64, '/eye/head_cmd', 10)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, 10)
        self.create_subscription(Vector3Stamped, '/eye/head_yaw', self.on_yaw, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_timer(5.0, self.report)
        self.get_logger().info(f'following robot tags {sorted(self.robot_ids)}, '
                               f'+-{math.degrees(self.follower.pan_range):.0f} deg')

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def on_yaw(self, msg):
        self.yaws[seconds(msg.header.stamp)] = msg.vector.z
        if len(self.yaws) > 50:
            for t in sorted(self.yaws)[:-50]:
                del self.yaws[t]

    def on_image(self, msg):
        stamp = seconds(msg.header.stamp)
        yaw = self.yaws.get(stamp)
        if self.K is None or yaw is None or time.time() - stamp > self.max_age:
            return
        self.frames += 1
        u = tag_column(self.detector.detect(self.bridge.imgmsg_to_cv2(msg, 'bgr8')), self.robot_ids)
        self.seen += u is not None
        cmd = self.follower.update(stamp, yaw, u, self.K[0, 0], self.K[0, 2])
        if cmd is not None:
            self.pub.publish(Float64(data=float(cmd)))

    def report(self):
        cmd = self.follower.cmd
        self.get_logger().info(f'robot tag in {self.seen}/{self.frames} frames, head '
                               + ('not started' if cmd is None else f'{math.degrees(cmd):.0f} deg'))
        self.seen = self.frames = 0


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(TagFollowNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
