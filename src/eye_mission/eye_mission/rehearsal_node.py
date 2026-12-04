"""Exercise the voice mission over ROS using isolated goal and pan topics.

Operator target. With `target_source:=operator` the node does not run OWLv2 or listen to
/eye/voice_transcript. The operator's laptop app isolates the object and the Reachy bridge
publishes its pixel box on /eye/operator_target. When the mission is idle the node finds the
camera pose from that frame, puts the box on the floor, and starts the same mission (DRIVE,
CONFIRM, REPORT) with that position as the target. If it cannot, it says why on
/eye/voice_report. `goal_topic` and `plan_topic` default to the isolated voice topics; a live
run uses the planner's own:

    ros2 run eye_mission voice_rehearsal --ros-args -p target_source:=operator -p goal_topic:=/goal -p plan_topic:=/plan
"""
import math
from collections import OrderedDict

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Float64, String

from eye_mission.command_parser import open_target
from eye_mission.mission import SCAN_TIMEOUT, Inputs, Mission, State
from eye_mission.open_vision import DEFAULT_IMAGE_SIZE, Owlv2Predictor, estimate_target, reachable_contact
from eye_mission.operator_target import PoseBuffer, TargetResolver, camera_calibration, parse_target
from eye_mission.scan import target_range
from eye_mission.vision_worker import FrameTag, VisionWorker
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
        model_dir = self.declare_parameter('open_model_dir', '').value
        model_image_size = self.declare_parameter('open_image_size', DEFAULT_IMAGE_SIZE).value
        max_age = self.declare_parameter('open_max_frame_age', 4.0).value
        target_source = self.declare_parameter('target_source', 'camera').value
        goal_topic = self.declare_parameter('goal_topic', '/eye/voice_goal').value
        plan_topic = self.declare_parameter('plan_topic', '/eye/voice_plan').value
        if target_source not in ('camera', 'operator'):
            raise ValueError("target_source must be 'camera' or 'operator'.")
        self.operator = target_source == 'operator'
        self.vision = None
        if not self.operator:
            if not model_dir:
                raise ValueError('Set open_model_dir to a local OWLv2 checkpoint directory.')
            if not math.isfinite(max_age) or not 0.6 <= max_age <= 6.0:
                raise ValueError('open_max_frame_age must be between 0.6 and 6.0 seconds.')
            self.open_max_frame_age_ns = int(max_age * 1e9)
            predictor = Owlv2Predictor(model_dir, model_image_size)

            def infer(bgr, name, transform, intrinsics, distortion):
                return estimate_target(predictor(bgr, name), bgr, transform, intrinsics,
                                       distortion, arena=self.arena, phrase=name)

            self.vision = VisionWorker(infer, prepare=predictor.load)
        self.mission_id = 0
        self.scan_start_ns = None
        self.images, self.cameras = OrderedDict(), OrderedDict()
        self.camera_infos = OrderedDict()
        self.state = self.scan = self.plan = self.sound = None
        self.goal_stamp = None
        self.pending = None
        self.processed = None
        self.goal_pub = self.create_publisher(PoseStamped, goal_topic, 10)
        self.pan_pub = self.create_publisher(Float64, '/eye/voice_head_cmd', 10)
        self.report_pub = self.create_publisher(String, '/eye/voice_report', 10)
        if self.operator:
            self.poses, self.resolver, self.operator_floor = PoseBuffer(), TargetResolver(), None
            self.create_subscription(String, '/eye/operator_target', self.on_operator_target, 10)
            self.create_timer(0.1, self.place_operator_target)
        else:
            self.poses = None
            self.create_subscription(String, '/eye/voice_transcript', self.on_transcript, 10)
        self.create_subscription(Float64, '/eye/voice_sound_bearing', self.on_sound, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, 10)
        self.create_subscription(PoseStamped, '/eye/camera_pose', self.on_camera, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Path, plan_topic, self.on_plan, 10)
        self.create_timer(0.1, self.tick)

    def on_transcript(self, msg):
        if self.mission.state is not State.IDLE or self.pending is not None:
            return
        name = open_target(msg.data)
        if name is None:
            self.report_pub.publish(String(data='Please ask me to find one object, like the blue shoe.'))
            return
        try:
            ready = self.vision.ready()
        except (OSError, ValueError, RuntimeError) as exc:
            self.get_logger().error(f'Could not load open vision model: {exc}', throttle_duration_sec=2.0)
            self.report_pub.publish(String(data='I could not load the camera model.'))
            return
        if not ready:
            self.report_pub.publish(String(data='My camera model is still loading. Please try again shortly.'))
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
        retain_sample(self.camera_infos, msg)

    def on_camera(self, msg):
        if msg.header.frame_id == 'world':
            retain_sample(self.cameras, msg)
            transform = optical_transform(msg.pose) if self.poses is not None else None
            if transform is not None:
                self.poses.add(nanos(msg), transform)

    def on_state(self, msg):
        self.state = msg

    def on_scan(self, msg):
        self.scan = msg

    def on_plan(self, msg):
        self.plan = msg

    def on_operator_target(self, msg):
        target = parse_target(msg.data)
        if target is None:
            self.get_logger().warn('Ignored a malformed operator target', throttle_duration_sec=2.0)
        elif self.mission.state is State.IDLE and self.pending is None:
            self.resolver.accept(target, self.get_clock().now().nanoseconds)

    def place_operator_target(self):
        """Put the operator's box on the floor, then hand the mission its command and target."""
        if not self.resolver.busy:
            return
        ns = self.get_clock().now().nanoseconds
        info = self.camera_infos[max(self.camera_infos)] if self.camera_infos else None
        calibration = camera_calibration(info) if info is not None else None
        result = self.resolver.poll(ns, self.poses, calibration, self.fresh_pose(ns), self.arena)
        if result is None:
            return
        if result.contact is None:
            self.report_pub.publish(String(data=result.say))
        else:
            self.operator_floor = result.contact
            self.pending = (ns, result.phrase, None)

    def fresh_pose(self, ns):
        """The robot's (x, y, yaw) in world if its state is recent, else None."""
        if (self.state is None or self.state.header.frame_id != 'world' or
                not 0 <= ns - nanos(self.state) < 500_000_000):
            return None
        state = self.state.pose.pose
        q = state.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pose = (state.position.x, state.position.y, yaw)
        return pose if np.isfinite(pose).all() else None

    def target_frame(self, now):
        stamps = self.images.keys() & self.cameras.keys() & self.camera_infos.keys()
        stamp = max(stamps, default=None)
        if stamp is None or stamp == self.processed:
            return None
        info = self.camera_infos[stamp]
        image, camera = self.images[stamp], self.cameras[stamp]
        if (not 0 <= now - stamp <= 600_000_000 or stamp < self.scan_start_ns or
                image.header.frame_id != info.header.frame_id or
                (image.width, image.height) != (info.width, info.height) or
                info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial')):
            return None
        self.processed = stamp
        k = np.asarray(info.k).reshape(3, 3)
        transform = optical_transform(camera.pose)
        if transform is None or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            return None
        bgr = self.converter.imgmsg_to_cv2(image, 'bgr8')
        return stamp, bgr, transform, k, np.asarray(info.d)

    def target(self, now, pose):
        if self.operator:
            floor, self.operator_floor = self.operator_floor, None
            return floor, False
        try:
            result = self.vision.poll(self.mission_id, self.scan_start_ns, now,
                                      self.open_max_frame_age_ns)
            if result is not None:
                if result.status == 'ambiguous':
                    return None, True
                if reachable_contact(result, pose, self.arena):
                    return result.contact, False
            if self.vision.busy:
                return None, False
            frame = self.target_frame(now)
            if frame is not None:
                stamp, bgr, *calibration = frame
                self.vision.submit(FrameTag(self.mission_id, stamp), bgr, self.mission.name,
                                   *calibration)
        except (cv2.error, CvBridgeError, ImportError, OSError, ValueError, RuntimeError) as exc:
            self.get_logger().warn(f'Could not process voice target frame: {exc}',
                                   throttle_duration_sec=2.0)
        return None, False

    def tick(self):
        now = self.get_clock().now()
        ns = now.nanoseconds
        pose = self.fresh_pose(ns)
        if pose is None:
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
            self.mission_id += 1
        previous = self.mission.state
        target, ambiguous = None, False
        if previous is State.SCAN and ns - self.scan_start_ns < int(SCAN_TIMEOUT * 1e9):
            target, ambiguous = self.target(ns, pose)
        output = self.mission.step(Inputs(ns * 1e-9, command=command, sound_pan=pan, target=target,
                                          pose=pose, lidar_range=reading, path_empty=path_empty,
                                          target_ambiguous=ambiguous))
        if previous is not State.SCAN and self.mission.state is State.SCAN:
            self.scan_start_ns = ns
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
    node = None
    try:
        node = RehearsalNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.vision is not None:
                node.vision.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
