"""Receive Reachy JPEG frames and relay head commands over the shared TCP protocol.

A frame header's head_pitch goes out as vector.y of /eye/head_yaw (yaw stays in vector.z). The
operator's isolated object arrives as a `target` message and is published on
/eye/operator_target as JSON, with its frame's stamp converted to this clock like image stamps.
"""
import json
import math
import socket
import threading
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import Vector3Stamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64, String

from eye_perception.camera_info import load_camera_yaml
from reachy_bridge import protocol


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def target_json(header, sync):
    """The /eye/operator_target JSON for a bridge `target` message, or None if it is malformed."""
    phrase, box = header.get('phrase'), header.get('box')
    score, stamp = header.get('score'), header.get('stamp')
    if (not isinstance(phrase, str) or not isinstance(box, list) or len(box) != 4 or
            not all(map(_finite, (*box, score, stamp)))):
        return None
    stamp_ns = round(sync.to_local(float(stamp)) * 1_000_000_000)
    return json.dumps({'phrase': phrase, 'box': box, 'score': score, 'stamp_ns': stamp_ns})


class ReachyBridgeNode(Node):
    def __init__(self):
        super().__init__('reachy_bridge_node')
        self.host = self.declare_parameter('host', '').value
        self.port = self.declare_parameter('port', protocol.PORT).value
        self.camera = load_camera_yaml(self.declare_parameter('camera_file', '').value)
        if not self.host:
            raise ValueError('set the Reachy bridge host')
        self.frame_id = self.declare_parameter('frame_id', 'reachy_camera_optical').value
        self.converter = CvBridge()
        self.images = self.create_publisher(Image, '/image_raw', qos_profile_sensor_data)
        self.infos = self.create_publisher(CameraInfo, '/camera_info', 10)
        self.yaws = self.create_publisher(Vector3Stamped, '/eye/head_yaw', 10)
        self.targets = self.create_publisher(String, '/eye/operator_target', 10)
        self.create_subscription(Float64, '/eye/head_cmd', self.on_pan, 10)
        self.create_timer(0.01, self.publish_latest)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = self.pan = self.target = None
        self.receiver = threading.Thread(target=self.receive, daemon=True)
        self.receiver.start()

    def on_pan(self, msg):
        if math.isfinite(msg.data):
            with self.lock:
                self.pan = (time.monotonic(), msg.data)

    def receive(self):
        while not self.stop.is_set():
            try:
                with socket.create_connection((self.host, self.port), timeout=2.0) as conn:
                    self.stream(conn)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if not self.stop.is_set():
                    self.get_logger().warn(f'Reachy stream disconnected: {exc}',
                                           throttle_duration_sec=5.0)
            with self.lock:
                self.latest = None
            self.stop.wait(1.0)

    def stream(self, conn):
        sync = protocol.ClockSync()
        next_sync = next_pan = 0.0
        kept = dropped = 0
        ages = []
        next_report = time.monotonic() + 5.0
        last_pan = None
        # Ask for frames instead of having them pushed, so none queue up on slow Wi-Fi.
        for _ in range(protocol.FRAMES_IN_FLIGHT):
            conn.sendall(protocol.frame_request())
        while not self.stop.is_set():
            now = time.monotonic()
            if now >= next_sync:
                conn.sendall(protocol.sync_request())
                next_sync = now + (2.0 if sync.ready else 0.25)
            with self.lock:
                pan = self.pan
            if now >= next_pan and pan is not None and now - pan[0] < 0.5 and pan[1] != last_pan:
                conn.sendall(protocol.pack({'type': 'head_cmd', 'pan': pan[1]}))
                last_pan, next_pan = pan[1], now + 0.35
            header, jpeg = protocol.receive(conn)
            if header['type'] == 'sync_rep':
                sync.add(header['t0'], header['t1'], time.time())
            elif header['type'] == 'frame':
                conn.sendall(protocol.frame_request())
                if not sync.ready:
                    continue
                stamp = sync.to_local(float(header['stamp']))
                age = time.time() - stamp
                if math.isfinite(stamp) and -0.1 <= age <= 1.0:
                    kept += 1
                    with self.lock:
                        self.latest = (stamp, jpeg, header.get('head_yaw'), header.get('head_pitch'))
                else:
                    dropped += 1
                if math.isfinite(age):
                    ages.append(age)
            elif header['type'] == 'target' and sync.ready:
                target = target_json(header, sync)
                if target is None:
                    self.get_logger().warn('Dropped a malformed operator target',
                                           throttle_duration_sec=5.0)
                else:
                    with self.lock:
                        self.target = target
            if now >= next_report:
                if dropped and ages:
                    ages.sort()
                    self.get_logger().warn(
                        f'dropped {dropped} of {kept + dropped} frames in 5 s (age outside '
                        f'-0.1..1.0 s). age min {ages[0]:.2f} median {ages[len(ages) // 2]:.2f} '
                        f'max {ages[-1]:.2f} s, clock offset {sync.offset:+.3f} '
                        f'+-{sync.uncertainty:.3f} s')
                kept = dropped = 0
                ages = []
                next_report = now + 5.0

    def publish_latest(self):
        with self.lock:
            latest, self.latest = self.latest, None
            target, self.target = self.target, None
        if target is not None:
            self.targets.publish(String(data=target))
        if latest is None:
            return
        stamp, jpeg, yaw, pitch = latest
        if not jpeg:
            return
        try:
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return
        cam = self.camera
        if image is None or image.shape[:2] != (cam['height'], cam['width']):
            self.get_logger().warn('Reachy frame does not match camera calibration resolution',
                                   throttle_duration_sec=5.0)
            return
        sec, nanosec = divmod(round(stamp * 1_000_000_000), 1_000_000_000)
        msg = self.converter.cv2_to_imgmsg(image, encoding='bgr8')
        msg.header.stamp = Time(sec=sec, nanosec=nanosec)
        msg.header.frame_id = self.frame_id
        info = CameraInfo()
        info.header = msg.header
        info.width, info.height = cam['width'], cam['height']
        info.k = cam['K'].ravel().tolist()
        info.d = cam['dist'].tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.column_stack((cam['K'], np.zeros(3))).ravel().tolist()
        info.distortion_model = cam['distortion_model']
        if yaw is not None and math.isfinite(yaw):
            heading = Vector3Stamped()
            heading.header = msg.header
            heading.vector.z = float(yaw)
            if pitch is not None and math.isfinite(pitch):
                heading.vector.y = float(pitch)
            self.yaws.publish(heading)
        self.infos.publish(info)
        self.images.publish(msg)

    def destroy_node(self):
        self.stop.set()
        self.receiver.join(timeout=3.0)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ReachyBridgeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
