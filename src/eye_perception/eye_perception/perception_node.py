"""The eye: Reachy's camera image in, robot fixes and an obstacle grid out.

SKELETON for workstream B. It starts, loads the tag layout and receives
images, but publishes nothing yet. The simulator publishes these same three
topics, so the rest of the stack does not wait on this node.

Subscribes   /image_raw (Image), /camera_info (CameraInfo)    from the Reachy bridge
Publishes    /eye/camera_pose (PoseStamped in `world`)        from the floor anchor tags
             /eye/robot_fix (PoseWithCovarianceStamped)       from the tags on the robot
             /eye/obstacle_grid (OccupancyGrid in `world`)    from obstacle_detector

Stamp every output with the IMAGE's header stamp (capture time), not now().
The EKF needs to know how old the fix is.
"""
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from eye_perception.tag_localizer import anchor_transform, robot_tag_transform


def load_tags(path):
    """Read tags.yaml into {id: T_robot_tag} and {id: T_world_tag}."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    robot = {int(i): robot_tag_transform(t['side'], cfg['robot_tag_offset'], t['z'])
             for i, t in cfg['robot_tags'].items()}
    anchors = {int(i): anchor_transform(t['x'], t['y'], t['yaw'])
               for i, t in cfg['anchor_tags'].items()}
    return cfg, robot, anchors


class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')
        path = self.declare_parameter('tags_file', '').value
        if not path:
            raise RuntimeError('set the tags_file parameter to the path of tags.yaml')
        self.cfg, self.robot_tags, self.anchor_tags = load_tags(path)
        self.K = None

        self.cam_pub = self.create_publisher(PoseStamped, '/eye/camera_pose', 10)
        self.fix_pub = self.create_publisher(PoseWithCovarianceStamped, '/eye/robot_fix', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/eye/obstacle_grid', 10)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'{len(self.robot_tags)} robot tags, {len(self.anchor_tags)} anchors')

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def on_image(self, msg):
        if self.K is None:
            return
        # TODO(B) 1. cv_bridge -> BGR; detect markers (cv2.aruco, dictionary in tags.yaml;
        #            Lab 4/7 ros2_aruco shows the calls for the OpenCV that ships with Humble).
        # TODO(B) 2. solvePnP per marker -> T_cam_tag.
        # TODO(B) 3. anchors seen -> tag_localizer.camera_from_anchor -> publish /eye/camera_pose.
        #            Keep the last camera pose while the head is still; drop it while it moves.
        # TODO(B) 4. robot tags seen -> tag_localizer.robot_from_tag -> publish /eye/robot_fix
        #            with a covariance, stamped msg.header.stamp.
        # TODO(B) 5. every ~0.5 s: obstacle_detector.detect_obstacles -> publish /eye/obstacle_grid.
        self.get_logger().warn('perception is not implemented yet', throttle_duration_sec=10.0)


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(PerceptionNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
