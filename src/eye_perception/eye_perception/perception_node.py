"""The eye: Reachy's camera image in, robot fixes and an obstacle grid out.

B2 done: camera pose from the floor anchors and robot fixes from the robot's tags
(the work is in tag_pipeline.py; this node only converts messages).
Uses tagged boxes and optionally a floor colour reference to map untagged obstacles.

Subscribes   /image_raw (Image), /camera_info (CameraInfo)    from the Reachy bridge
             /state (Odometry, optional)                      fused robot pose for obstacle distances
Publishes    /eye/camera_pose (PoseStamped in `world`)        from the floor anchor tags
             /eye/robot_fix (PoseWithCovarianceStamped)       from the tags on the robot
             /eye/obstacle_grid (OccupancyGrid in `world`)    visible floor, obstacles and unknowns
             /eye/obstacles (PoseArray in `world`)            3D (X, Y, Z) centroids of YOLO obstacles
             /eye/objects (String, JSON)                      the same obstacles with labels, for object_goal_node

Every output is stamped with the IMAGE's header stamp (capture time), not now():
the EKF needs to know how old the fix is.

/eye/camera_pose orientation uses the camera body frame (x along the view, y left,
z up), the same as the simulator, not the OpenCV optical frame.

Parameters
  tags_file            path to tags.yaml (required)
  camera_pose_max_age  s; keep using the last camera pose this long with no anchor in view.
                       0 (the default): keep it until an anchor is seen again
  max_tilt_deg         reject robot solves tipped further than this (mirror-pose guard)
  max_camera_roll_deg  reject anchor solves that roll the camera further than this (same guard)
  pixel_noise          px, heading_noise_deg: noise floors for the pose fit
  floor_reference      image crop of unobstructed floor for tag-free segmentation
  moving_camera       require yaw telemetry during a short anchor dropout
  reachy_pivot        measured pan pivot as x,y in world, in metres
  arena_width, arena_height   m; the grid covers exactly this, origin at the arena corner (2.0, 1.5)
  grid_resolution      m per cell (0.025)
  grid_period          s; publish the grid at most this often, by image capture time (0.5)
  box_hold             s; keep a box's last pose this long after its tag was last seen, so one
                       missed detection does not erase it (2.0). A box not seen for longer is gone.
  yolo_period          s between YOLO runs; 0 runs it on every frame
  yolo_forget_misses   a YOLO object is kept until Reachy has looked at its spot this many YOLO
                       runs in a row, in view and not hidden, and found nothing there (5)
  yolo_confirm_window  s; an object seen only once is dropped if not seen again within this (5.0)
"""
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, PoseWithCovarianceStamped, Vector3Stamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from eye_perception.obstacle_detector import OCCUPIED, detect_obstacles, floor_model, tagged_box_grid
from eye_perception.obstacle_memory import ObstacleMemory, in_clear_view
from eye_perception.tag_localizer import camera_body
from eye_perception.tag_pipeline import TagPipeline, load_tags, quaternion
from eye_perception.yolo_obstacles import (YoloDetector, camera_from_mount,
                                           localize_detections, objects_json, yolo_obstacle_grid)

WORLD = 'world'


class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')
        path = self.declare_parameter('tags_file', '').value
        if not path:
            raise RuntimeError('set the tags_file parameter to the path of tags.yaml')
        cfg, robot_tags, anchor_tags, self.box_tags = load_tags(path)
        pivot_text = self.declare_parameter('reachy_pivot', '').value
        pivot = [float(coord) for coord in pivot_text.split(',')] if pivot_text else None
        if pivot is not None and (len(pivot) != 2 or not np.all(np.isfinite(pivot))):
            raise ValueError('reachy_pivot must be the measured x,y of the pan axis in world')
        self.head_yaw = None
        self.pipeline = TagPipeline(
            cfg, robot_tags, anchor_tags,
            camera_pose_max_age=self.declare_parameter('camera_pose_max_age', 0.0).value,
            max_tilt=math.radians(self.declare_parameter('max_tilt_deg', 20.0).value),
            pixel_noise=self.declare_parameter('pixel_noise', 1.5).value,
            heading_noise=math.radians(self.declare_parameter('heading_noise_deg', 2.0).value),
            max_camera_roll=math.radians(self.declare_parameter('max_camera_roll_deg', 45.0).value),
            moving_camera=self.declare_parameter('moving_camera', False).value, pan_pivot=pivot)
        self.arena = (self.declare_parameter('arena_width', 2.0).value,
                      self.declare_parameter('arena_height', 1.5).value)
        self.resolution = self.declare_parameter('grid_resolution', 0.025).value
        self.grid_period = self.declare_parameter('grid_period', 0.5).value
        self.box_hold = self.declare_parameter('box_hold', 2.0).value
        self.floor = None
        reference = self.declare_parameter('floor_reference', '').value
        if reference:
            image = cv2.imread(reference, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'cannot read floor reference: {reference}')
            self.floor = floor_model(image)
        yolo_model = self.declare_parameter('yolo_model', '').value
        yolo_conf = float(self.declare_parameter('yolo_conf', 0.30).value)
        yolo_classes = self.declare_parameter('yolo_classes', '').value
        yolo_ignore = self.declare_parameter('yolo_ignore_classes', '').value
        self.yolo = (YoloDetector(yolo_model, conf_threshold=yolo_conf,
                                  classes=yolo_classes, ignore_classes=yolo_ignore)
                     if yolo_model else None)
        # YOLO on a laptop CPU takes long enough that frames queue up behind it, and the robot
        # fixes then reach the EKF too late to use. Objects that sit still don't need it on every
        # frame: 0 runs it on every frame, a positive value at most once per that many seconds.
        self.yolo_period = float(self.declare_parameter('yolo_period', 0.0).value)
        self.yolo_stamp = None
        cam_h = float(self.declare_parameter('camera_height', 0.0).value)
        cam_pitch = float(self.declare_parameter('camera_pitch_deg', 25.0).value)
        self.mount_cam = camera_from_mount(cam_h, cam_pitch) if cam_h > 0.0 else None
        self.state_pose = None              # latest (x, y, yaw) from /state
        self.box_last = {}                  # {id: (stamp last seen, T_world_box)}
        # YOLO objects stay on the map until Reachy sees their spot empty (obstacle_memory.py).
        self.yolo_memory = ObstacleMemory(
            forget_misses=int(self.declare_parameter('yolo_forget_misses', 5).value),
            confirm_window=float(self.declare_parameter('yolo_confirm_window', 5.0).value))
        self.grid_stamp = None              # capture time of the last grid published
        self.bridge = CvBridge()
        self.K = None
        self.dist = None

        self.cam_pub = self.create_publisher(PoseStamped, '/eye/camera_pose', 10)
        self.fix_pub = self.create_publisher(PoseWithCovarianceStamped, '/eye/robot_fix', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/eye/obstacle_grid', 10)
        self.obs_pub = self.create_publisher(PoseArray, '/eye/obstacles', 10)
        self.objects_pub = self.create_publisher(String, '/eye/objects', 10)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, 10)
        self.create_subscription(Vector3Stamped, '/eye/head_yaw', self.on_yaw, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'{len(robot_tags)} robot tags, {len(anchor_tags)} anchors, '
                               f'dictionary {cfg["dictionary"]}')

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)
        self.dist = np.array(msg.d, dtype=float)

    def on_yaw(self, msg):
        if math.isfinite(msg.vector.z):
            stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            self.head_yaw = (stamp, msg.vector.z)

    def on_state(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        if math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(yaw):
            self.state_pose = (float(p.x), float(p.y), float(yaw))

    def on_image(self, msg):
        if self.K is None:
            self.get_logger().warn('no /camera_info yet', throttle_duration_sec=5.0)
            return
        encoding = 'mono8' if msg.encoding in ('mono8', '8UC1') else 'bgr8'
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        yaw = None
        if self.head_yaw is not None and 0 <= stamp - self.head_yaw[0] <= 0.15:
            yaw = self.head_yaw[1]
        result = self.pipeline.process(image, stamp, self.K, self.dist, head_yaw=yaw)

        if result.camera is not None:
            self.publish_camera(msg.header.stamp, result.camera)
        if result.fix is not None:
            self.publish_fix(msg.header.stamp, result.fix)
        if result.stale_camera:
            self.get_logger().warn('robot tags in view but no recent camera pose: no anchor tag '
                                   'seen yet, or not for camera_pose_max_age',
                                   throttle_duration_sec=5.0)
        if result.unknown:
            self.get_logger().warn(f'tags not in tags.yaml: {sorted(result.unknown)}',
                                   throttle_duration_sec=10.0)

        self.box_last.update({i: (stamp, T) for i, T in result.boxes.items()})
        self.box_last = {i: (t, T) for i, (t, T) in self.box_last.items()
                         if stamp - t <= self.box_hold}
        cam = self.pipeline.camera_pose(stamp, head_yaw=yaw)
        if cam is None and self.mount_cam is not None:
            cam = self.mount_cam
        robot_pose = tuple(result.fix.pose) if result.fix is not None else self.state_pose
        yolo_due = self.yolo_stamp is None or not 0 <= stamp - self.yolo_stamp < self.yolo_period
        if self.yolo is not None and cam is not None and yolo_due:
            self.yolo_stamp = stamp
            dets = self.yolo.detect(image)
            fresh = localize_detections(
                dets, image.shape, self.K, cam, dist=self.dist,
                robot_pose=robot_pose, arena=self.arena,
                ignore_tags=list(result.corners.values()),
            )
            robot_xy = robot_pose[:2] if robot_pose is not None else None
            size = (image.shape[1], image.shape[0])
            self.yolo_memory.update(
                stamp, fresh,
                lambda obs, others: in_clear_view(obs, others, cam, self.K, size, robot_xy),
                robot_xy=robot_xy)
            self.publish_obstacles(msg.header.stamp, fresh)
            self.publish_objects(stamp, fresh)
        if cam is not None and (self.grid_stamp is None or stamp - self.grid_stamp >= self.grid_period):
            self.grid_stamp = stamp
            self.publish_grid(msg.header.stamp, image, cam, result)

    def publish_obstacles(self, stamp, obstacles):
        msg = PoseArray()
        msg.header.stamp = stamp
        msg.header.frame_id = WORLD
        for obs in obstacles:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = obs.xyz
            pose.orientation.z = math.sin(obs.yaw_rad / 2.0)
            pose.orientation.w = math.cos(obs.yaw_rad / 2.0)
            msg.poses.append(pose)
        self.obs_pub.publish(msg)

    def publish_objects(self, stamp, obstacles):
        self.objects_pub.publish(String(data=objects_json(stamp, obstacles)))

    def publish_grid(self, stamp, image, cam, result):
        poses = {i: T for i, (_, T) in self.box_last.items()}
        tagged = tagged_box_grid(poses, self.box_tags, self.arena, self.resolution)
        remembered = self.yolo_memory.obstacles()
        if remembered:
            yolo_grid = yolo_obstacle_grid(remembered, self.arena, self.resolution)
            tagged = np.where((tagged == OCCUPIED) | (yolo_grid == OCCUPIED), OCCUPIED, tagged)
        robot_xy = (result.fix.pose[:2] if result.fix is not None
                    else (self.state_pose[:2] if self.state_pose is not None else None))
        ignore = [corners for i, corners in result.corners.items() if i not in self.box_tags]
        data = detect_obstacles(image, self.K, cam, self.arena, self.resolution, robot_xy,
                                model=self.floor, dist=self.dist, tagged=tagged, ignore_tags=ignore)
        msg = OccupancyGrid()
        msg.header.stamp = stamp                      # capture time
        msg.header.frame_id = WORLD
        msg.info.resolution = float(self.resolution)
        msg.info.height, msg.info.width = data.shape
        msg.info.origin.orientation.w = 1.0           # origin position stays (0, 0)
        msg.data = data.ravel().tolist()              # row-major, row 0 at the origin
        self.grid_pub.publish(msg)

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
