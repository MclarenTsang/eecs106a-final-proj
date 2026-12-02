"""Exercise the voice mission over ROS using isolated goal and pan topics."""
import math
from collections import OrderedDict

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Float64, String

from eye_mission.mission import Inputs, Mission, State
from eye_mission.scan import target_range
from eye_mission.target_detector import locate, spoken_target
from eye_perception.tag_localizer import R_CV_BODY, make_T
from eye_planning.costmap import laser_pose


def nanos(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def retain_sample(buffer, message):
    buffer[nanos(message)] = message
    if len(buffer) > 8:
        buffer.popitem(last=False)


def optical_transform(pose):
    p, q = pose.position, pose.orientation
    axis = np.array([q.x, q.y, q.z])
    scale = np.linalg.norm(axis)
    if not np.isfinite([p.x, p.y, p.z, q.w, *axis]).all() or scale + abs(q.w) < 1e-8:
        return None
    rotation = np.eye(3)
    if scale > 1e-8:
        rotation = cv2.Rodrigues(axis * (2 * math.atan2(scale, q.w) / scale))[0]
    return make_T(rotation @ R_CV_BODY.T, (p.x, p.y, p.z))


class RehearsalNode(Node):
    def __init__(self):
        super().__init__('voice_rehearsal')
        self.mission = Mission()
        self.converter = CvBridge()
        self.arena = tuple(self.declare_parameter(name, default).value for name, default in
                           (('arena_width', 3.0), ('arena_height', 2.0)))
        self.laser = tuple(self.declare_parameter('laser_' + axis, 0.0).value
                           for axis in ('x', 'y', 'yaw'))
        self.ball_radius = self.declare_parameter('ball_radius', 0.04).value
        self.images, self.cameras = OrderedDict(), OrderedDict()
        self.info = self.state = self.scan = self.plan = self.sound = None
        self.goal_stamp = None
        self.pending = None
        self.processed = None
        self.goal_pub = self.create_publisher(PoseStamped, '/eye/voice_goal', 10)
        self.pan_pub = self.create_publisher(Float64, '/eye/voice_head_cmd', 10)
        self.report_pub = self.create_publisher(String, '/eye/voice_report', 10)
        self.create_subscription(String, '/eye/voice_transcript', self.on_transcript, 10)
        self.create_subscription(Float64, '/eye/voice_sound_bearing', self.on_sound, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, 10)
        self.create_subscription(PoseStamped, '/eye/camera_pose', self.on_camera, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Path, '/eye/voice_plan', self.on_plan, 10)
        self.create_timer(0.1, self.tick)

    def on_transcript(self, msg):
        if self.mission.state is not State.IDLE or self.pending is not None:
            return
        name = spoken_target(msg.data)
        if name is None:
            self.report_pub.publish(String(data='Please ask me to find one supported object.'))
            return
        now = self.get_clock().now().nanoseconds
        pan = self.sound[1] if self.sound is not None and 0 <= now - self.sound[0] < 1e9 else None
        self.pending = (now, name, pan)

    def on_sound(self, msg):
        if math.isfinite(msg.data) and abs(msg.data) <= math.radians(145):
            self.sound = (self.get_clock().now().nanoseconds, msg.data)

    def on_image(self, msg):
        retain_sample(self.images, msg)

    def on_info(self, msg):
        self.info = msg

    def on_camera(self, msg):
        if msg.header.frame_id == 'world':
            retain_sample(self.cameras, msg)

    def on_state(self, msg):
        self.state = msg

    def on_scan(self, msg):
        self.scan = msg

    def on_plan(self, msg):
        self.plan = msg

    def target(self, now):
        info = self.info
        stamp = max(self.images.keys() & self.cameras.keys(), default=None)
        if stamp is None or info is None or stamp == self.processed:
            return None
        image, camera = self.images[stamp], self.cameras[stamp]
        if (not 0 <= now - stamp <= 600_000_000 or stamp * 1e-9 < self.mission.since or
                image.header.frame_id != info.header.frame_id or
                (image.width, image.height) != (info.width, info.height) or
                info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial')):
            return None
        self.processed = stamp
        k = np.asarray(info.k).reshape(3, 3)
        transform = optical_transform(camera.pose)
        if transform is None or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            return None
        try:
            bgr = self.converter.imgmsg_to_cv2(image, 'bgr8')
            return locate(bgr, self.mission.name, transform, k, np.asarray(info.d),
                          arena=self.arena, ball_radius=self.ball_radius)
        except (cv2.error, ValueError, RuntimeError) as exc:
            self.get_logger().warn(f'Could not process voice target frame: {exc}',
                                   throttle_duration_sec=2.0)
            return None

    def tick(self):
        now = self.get_clock().now()
        ns = now.nanoseconds
        if (self.state is None or self.state.header.frame_id != 'world' or
                not 0 <= ns - nanos(self.state) < 500_000_000):
            return
        state = self.state.pose.pose
        q = state.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pose = (state.position.x, state.position.y, yaw)
        if not np.isfinite(pose).all():
            return
        reading = None
        if self.scan is not None and 0 <= ns - nanos(self.scan) < 250_000_000:
            scan = self.scan
            reading = target_range(scan.ranges, scan.angle_min, scan.angle_increment,
                                   scan.range_min, scan.range_max, laser_pose(pose, self.laser),
                                   self.mission.target)
        path_empty = (self.goal_stamp is not None and self.plan is not None and
                      nanos(self.plan) >= self.goal_stamp and not self.plan.poses)
        pending, self.pending = self.pending, None
        command = pan = None
        if pending is not None and 0 <= ns - pending[0] < 1e9:
            _, command, pan = pending
        target = self.target(ns) if self.mission.state is State.SCAN else None
        output = self.mission.step(Inputs(ns * 1e-9, command=command, sound_pan=pan, target=target,
                                          pose=pose, lidar_range=reading, path_empty=path_empty))
        if output.goal is not None and self.goal_stamp is None:
            goal = PoseStamped()
            goal.header.stamp, goal.header.frame_id = now.to_msg(), 'world'
            goal.pose.position.x, goal.pose.position.y = output.goal
            goal.pose.orientation.w = 1.0
            self.goal_stamp = ns
            self.goal_pub.publish(goal)
        if output.pan is not None:
            self.pan_pub.publish(Float64(data=output.pan))
        if output.say is not None:
            self.report_pub.publish(String(data=output.say))
            self.goal_stamp = None


def main(args=None):
    rclpy.init(args=args)
    node = RehearsalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
