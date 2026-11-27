"""The eye: Reachy's camera image in, robot fixes and an obstacle grid out.

B2 done: camera pose from the floor anchors and robot fixes from the robot's tags
(the work is in tag_pipeline.py; this node only converts messages). The obstacle
grid is not implemented yet (B3/B5): the simulator publishes it meanwhile.

Subscribes   /image_raw (Image), /camera_info (CameraInfo)    from the Reachy bridge
Publishes    /eye/camera_pose (PoseStamped in `world`)        from the floor anchor tags
             /eye/robot_fix (PoseWithCovarianceStamped)       from the tags on the robot
             /eye/obstacle_grid (OccupancyGrid in `world`)    from obstacle_detector (TODO B3)

Every output is stamped with the IMAGE's header stamp (capture time), not now():
the EKF needs to know how old the fix is.

/eye/camera_pose orientation uses the camera body frame (x along the view, y left,
z up), the same as the simulator, not the OpenCV optical frame.

Parameters
  tags_file            path to tags.yaml (required)
  camera_pose_max_age  s; keep using the last camera pose this long with no anchor in view
  max_tilt_deg         reject robot solves tipped further than this (mirror-pose guard)
  pixel_noise          px, heading_noise_deg: inputs to the stand-in fix covariance
"""
import math

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from eye_perception.tag_localizer import camera_body
from eye_perception.tag_pipeline import TagPipeline, load_tags, quaternion

WORLD = 'world'


class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')
        path = self.declare_parameter('tags_file', '').value
        if not path:
            raise RuntimeError('set the tags_file parameter to the path of tags.yaml')
        cfg, robot_tags, anchor_tags = load_tags(path)
        self.pipeline = TagPipeline(
            cfg, robot_tags, anchor_tags,
            camera_pose_max_age=self.declare_parameter('camera_pose_max_age', 1.0).value,
            max_tilt=math.radians(self.declare_parameter('max_tilt_deg', 20.0).value),
            pixel_noise=self.declare_parameter('pixel_noise', 1.5).value,
            heading_noise=math.radians(self.declare_parameter('heading_noise_deg', 2.0).value))
        self.bridge = CvBridge()
        self.K = None
        self.dist = None

        self.cam_pub = self.create_publisher(PoseStamped, '/eye/camera_pose', 10)
        self.fix_pub = self.create_publisher(PoseWithCovarianceStamped, '/eye/robot_fix', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/eye/obstacle_grid', 10)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'{len(robot_tags)} robot tags, {len(anchor_tags)} anchors, '
                               f'dictionary {cfg["dictionary"]}')

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)
        self.dist = np.array(msg.d, dtype=float)

    def on_image(self, msg):
        if self.K is None:
            self.get_logger().warn('no /camera_info yet', throttle_duration_sec=5.0)
            return
        encoding = 'mono8' if msg.encoding in ('mono8', '8UC1') else 'bgr8'
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        result = self.pipeline.process(image, stamp, self.K, self.dist)

        if result.camera is not None:
            self.publish_camera(msg.header.stamp, result.camera)
        if result.fix is not None:
            self.publish_fix(msg.header.stamp, result.fix)
        if result.stale_camera:
            self.get_logger().warn('robot tags in view but no recent camera pose: no anchor tag '
                                   'seen for camera_pose_max_age', throttle_duration_sec=5.0)
        if result.unknown:
            self.get_logger().warn(f'tags not in tags.yaml: {sorted(result.unknown)}',
                                   throttle_duration_sec=10.0)
        # TODO(B3/B5) every ~0.5 s: obstacle_detector.detect_obstacles -> publish /eye/obstacle_grid.

    def publish_camera(self, stamp, T_world_cam):
        body = camera_body(T_world_cam)
        msg = PoseStamped()
        msg.header.stamp = stamp                      # capture time
        msg.header.frame_id = WORLD
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in body[:3, 3])
        q = quaternion(body[:3, :3])
        msg.pose.orientation.x, msg.pose.orientation.y = float(q[0]), float(q[1])
        msg.pose.orientation.z, msg.pose.orientation.w = float(q[2]), float(q[3])
        self.cam_pub.publish(msg)

    def publish_fix(self, stamp, fix):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = stamp                      # capture time, already in the past
        msg.header.frame_id = WORLD
        x, y, yaw = (float(v) for v in fix.pose)
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        for i, a in enumerate((0, 1, 5)):             # x, y, yaw rows of the 6x6, as the simulator does
            for j, b in enumerate((0, 1, 5)):
                cov[6 * a + b] = float(fix.cov[i, j])
        msg.pose.covariance = cov
        self.fix_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(PerceptionNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
