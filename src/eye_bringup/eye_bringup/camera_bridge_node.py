"""Gets camera frames from Reachy's bridge.py and publishes them on /image_raw.

    ros2 run eye_bringup camera_bridge_node --ros-args -p host:=<reachy-host>

Publishes    /image_raw (Image, bgr8, sensor data QoS)

The stamp on each image is the "stamp" bridge.py sends. Note: bridge.py takes that time on
Reachy right before get_frame(), so it is not exactly when the camera took the picture, and it
uses Reachy's clock. The clocks need to be synced for the EKF to use it.

protocol.py is copied from reachy_bridge/ since colcon skips that folder. A test checks they match.

TODO(A) publish /camera_info after calibrating. perception_node waits for it.
TODO(A) send /eye/head_cmd to the bridge (head commands not tried on the robot yet).
"""
import socket
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image

from eye_bringup import protocol


class CameraBridgeNode(Node):

    def __init__(self):
        super().__init__('camera_bridge_node')
        self.host = self.declare_parameter('host', '').value
        self.port = self.declare_parameter('port', protocol.PORT).value
        self.frame_id = self.declare_parameter('frame_id', 'reachy_camera').value
        if not self.host:
            raise RuntimeError('need the host parameter (where bridge.py is running)')

        self.pub = self.create_publisher(Image, '/image_raw', qos_profile_sensor_data)

        # one thread reads the socket, the other publishes. we only keep the newest frame
        # so if publishing is slow we skip frames instead of falling behind
        self.latest = None
        self.lock = threading.Lock()
        self.new_frame = threading.Event()
        threading.Thread(target=self.read_loop, daemon=True).start()
        threading.Thread(target=self.publish_loop, daemon=True).start()

        # print how it's doing every 5 s
        self.received = self.published = 0
        self.age = self.head_yaw = 0.0
        self.create_timer(5.0, self.print_stats)

    def read_loop(self):
        while rclpy.ok():
            try:
                with socket.create_connection((self.host, self.port), timeout=15) as conn:
                    conn.settimeout(60)  # wifi needed a long timeout with view_camera.py too
                    self.get_logger().info(f'connected to {self.host}:{self.port}')
                    # ask for one frame at a time so old frames don't queue up on the wifi
                    conn.sendall(protocol.pack({'type': 'next_frame'}))
                    while rclpy.ok():
                        header, payload = protocol.receive(conn)
                        if header['type'] == 'frame':
                            conn.sendall(protocol.pack({'type': 'next_frame'}))
                            self.received += 1
                            with self.lock:
                                self.latest = (header, payload)
                            self.new_frame.set()
            except (OSError, ConnectionError) as e:
                self.get_logger().warn(f'lost bridge ({e}), retrying')
                time.sleep(2.0)

    def publish_loop(self):
        while rclpy.ok():
            self.new_frame.wait()
            self.new_frame.clear()
            with self.lock:
                header, payload = self.latest

            frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            msg = Image()
            msg.header.stamp = Time(nanoseconds=int(header['stamp'] * 1e9)).to_msg()
            msg.header.frame_id = self.frame_id
            msg.height, msg.width = frame.shape[:2]
            msg.encoding = 'bgr8'
            msg.step = msg.width * 3
            msg.data.frombytes(frame.tobytes())  # msg.data = bytes(...) was way too slow
            self.pub.publish(msg)
            self.published += 1

            # age includes the network delay and any clock difference between the two machines
            self.age = self.get_clock().now().nanoseconds / 1e9 - header['stamp']
            self.head_yaw = header['head_yaw']

    def print_stats(self):
        self.get_logger().info(f'received {self.received / 5:.1f}/s  published {self.published / 5:.1f}/s  '
                               f'age {self.age:.3f}s  head_yaw {self.head_yaw:.2f}')
        self.received = self.published = 0


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(CameraBridgeNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
