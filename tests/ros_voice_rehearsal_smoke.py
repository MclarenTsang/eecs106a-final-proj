"""Check the ROS audio-transcript adapter using only synthetic sensor publishers."""
import argparse
import math
import subprocess
import sys
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Float64, String

from voice_fixture import BOX, TARGET, target_frame
from eye_perception.tag_localizer import camera_body
from eye_perception.tag_pipeline import quaternion


def run_open_fixture_worker():
    from unittest.mock import patch

    from eye_mission import rehearsal_node
    from eye_mission.open_vision import Detection

    class InjectedDetector:
        def __init__(self, model_dir, image_size):
            assert model_dir == 'fixture' and image_size == 640

        def load(self):
            return None

        def __call__(self, image, name):
            assert image.shape == (560, 840, 3) and name == 'blue shoe'
            time.sleep(0.35)
            return [Detection(BOX, 0.60)]

    with patch.object(rehearsal_node, 'Owlv2Predictor', InjectedDetector):
        rehearsal_node.main(['--ros-args', '-p', 'open_model_dir:=fixture'])


def smoke():
    process = subprocess.Popen([sys.executable, __file__, '--fixture-worker'])
    rclpy.init()
    node = rclpy.create_node('voice_rehearsal_fixture')
    voice = node.create_publisher(String, '/eye/voice_transcript', 10)
    images = node.create_publisher(Image, '/image_raw', 10)
    cameras = node.create_publisher(PoseStamped, '/eye/camera_pose', 10)
    intrinsics = node.create_publisher(CameraInfo, '/camera_info', 10)
    states = node.create_publisher(Odometry, '/state', 10)
    scans = node.create_publisher(LaserScan, '/scan', 10)
    goals, pans, reports = [], [], []
    node.create_subscription(PoseStamped, '/eye/voice_goal', goals.append, 10)
    node.create_subscription(Float64, '/eye/voice_head_cmd', pans.append, 10)
    node.create_subscription(String, '/eye/voice_report', reports.append, 10)
    target = 'blue shoe'
    pixels, optical, k = target_frame()
    image = CvBridge().cv2_to_imgmsg(pixels, 'bgr8')
    image.header.frame_id = 'camera'
    info = CameraInfo(width=image.width, height=image.height, k=k.ravel().tolist())
    info.header.frame_id = 'camera'
    cam = PoseStamped()
    cam.header.frame_id = 'world'
    cam.pose.position.x, cam.pose.position.y, cam.pose.position.z = optical[:3, 3].tolist()
    q = quaternion(camera_body(optical)[:3, :3])
    cam.pose.orientation.x, cam.pose.orientation.y, cam.pose.orientation.z, cam.pose.orientation.w = q
    state = Odometry()
    state.header.frame_id = 'world'
    state.pose.pose.orientation.w = 1.0
    sent = False
    try:
        deadline = time.monotonic() + 20
        while not reports and process.poll() is None and time.monotonic() < deadline:
            stamp = node.get_clock().now().to_msg()
            for msg in (state, cam, image, info):
                msg.header.stamp = stamp
            position = state.pose.pose.position
            if goals:
                point = goals[-1].pose.position
                position.x, position.y = point.x, point.y
                scan = LaserScan(range_min=0.12, range_max=3.5,
                                 angle_min=0.0, angle_increment=math.pi / 180)
                bearing = math.atan2(TARGET[1] - point.y, TARGET[0] - point.x)
                scan.ranges = [float('inf')] * 360
                scan.ranges[round(math.degrees(bearing)) % 360] = 0.26
                scan.header.stamp = stamp
                scans.publish(scan)
            else:
                position.x, position.y = 0.3, 0.3
            states.publish(state)
            intrinsics.publish(info)
            images.publish(image)
            cameras.publish(cam)
            if not sent and voice.get_subscription_count():
                voice.publish(String(data=f'Find the {target}, please.'))
                sent = True
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.06)
        assert pans, 'scan command was not produced'
        assert len(pans) > 1, 'scan timer did not continue while inference ran'
        assert len(goals) == 1, f'expected one isolated goal, got {len(goals)}'
        point = goals[0].pose.position
        assert np.isclose(math.dist((point.x, point.y), TARGET), 0.30, atol=0.015)
        assert [report.data for report in reports] == [f'I am at the {target}.']
        assert node.count_publishers('/goal') == 0 and node.count_publishers('/eye/head_cmd') == 0
        print(f'ROS rehearsal with injected detections published an isolated goal and confirmed the {target}.')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture_worker:
        run_open_fixture_worker()
    else:
        smoke()
