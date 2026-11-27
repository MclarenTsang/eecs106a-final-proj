"""perception_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed (B2).

Feeds rendered camera frames to the node and checks what it publishes: message
types, frames, capture-time stamps, the covariance layout the EKF reads, and the
camera body-frame orientation.
"""
import math
import os

import numpy as np
import pytest

import fake_ros

pytest.importorskip('cv2')

from eye_perception.synthetic import Scene, camera_matrix, look_at  # noqa: E402
from eye_perception.tag_localizer import make_T, rot_z  # noqa: E402
from eye_perception.tag_pipeline import load_tags  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = os.path.join(ROOT, 'src', 'eye_perception', 'config', 'tags.yaml')
K = camera_matrix()
T_WORLD_CAM = look_at([0.8, -1.0, 0.75], [0.5, 0.4, 0.0])
ROBOT = np.array([0.6, 0.6, math.radians(80)])


@pytest.fixture
def node(monkeypatch):
    mod = fake_ros.load('eye_perception.perception_node', monkeypatch, {'tags_file': TAGS})
    return mod.PerceptionNode()


def render(anchor=True, robot=True):
    cfg, robot_tags, anchor_tags = load_tags(TAGS)
    scene = Scene(K)
    if anchor:
        scene.add_tag_world(10, cfg['anchor_tag_size'], T_WORLD_CAM, anchor_tags[10])
    if robot:
        T_world_robot = make_T(rot_z(ROBOT[2]), [ROBOT[0], ROBOT[1], 0.0])
        scene.add_tag_world(2, cfg['robot_tag_size'], T_WORLD_CAM, T_world_robot @ robot_tags[2])
    return scene.render()


def yaw_of(q):
    return 2.0 * math.atan2(q.z, q.w)


def test_requires_a_tags_file(monkeypatch):
    mod = fake_ros.load('eye_perception.perception_node', monkeypatch, {})
    with pytest.raises(RuntimeError):
        mod.PerceptionNode()


def test_waits_for_camera_info(node):
    node.subs['/image_raw'](fake_ros.image(render(), stamp=5.0))
    assert node.pubs['/eye/robot_fix'].last is None
    assert any('camera_info' in text for _, text in node.logger.lines)


def test_publishes_camera_pose_and_fix_stamped_at_capture(node):
    node.subs['/camera_info'](fake_ros.camera_info(K))
    node.subs['/image_raw'](fake_ros.image(render(), stamp=12.25))

    cam = node.pubs['/eye/camera_pose'].last
    assert cam.header.frame_id == 'world'
    assert (cam.header.stamp.sec, cam.header.stamp.nanosec) == (12, 250000000)
    p = cam.pose.position
    assert np.linalg.norm([p.x - 0.8, p.y + 1.0, p.z - 0.75]) < 0.03
    # Body frame: x along the view. The camera looks toward (0.5, 0.4) from (0.8, -1.0).
    view_yaw = math.atan2(0.4 + 1.0, 0.5 - 0.8)
    q = cam.pose.orientation
    assert np.isclose(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2, 1.0)
    x_axis = np.array([1 - 2 * (q.y ** 2 + q.z ** 2), 2 * (q.x * q.y + q.z * q.w)])
    assert abs(math.remainder(math.atan2(x_axis[1], x_axis[0]) - view_yaw, 2 * math.pi)) < math.radians(2)

    fix = node.pubs['/eye/robot_fix'].last
    assert fix.header.frame_id == 'world'
    assert (fix.header.stamp.sec, fix.header.stamp.nanosec) == (12, 250000000)
    pos = fix.pose.pose.position
    assert math.hypot(pos.x - ROBOT[0], pos.y - ROBOT[1]) < 0.05
    assert abs(math.remainder(yaw_of(fix.pose.pose.orientation) - ROBOT[2], 2 * math.pi)) < math.radians(3)
    cov = np.array(fix.pose.covariance).reshape(6, 6)
    assert cov[0, 0] > 0 and cov[1, 1] > 0 and cov[5, 5] > 0     # x, y, yaw filled
    assert np.allclose(cov, cov.T)
    assert np.all(cov[2:5, :] == 0) and np.all(cov[:, 2:5] == 0)  # z, roll, pitch left empty


def test_no_anchor_for_too_long_means_no_fix_and_a_warning(node):
    node.subs['/camera_info'](fake_ros.camera_info(K))
    node.subs['/image_raw'](fake_ros.image(render(robot=False), stamp=1.0))
    node.subs['/image_raw'](fake_ros.image(render(anchor=False), stamp=1.5))
    assert len(node.pubs['/eye/robot_fix'].sent) == 1              # camera pose still fresh
    node.subs['/image_raw'](fake_ros.image(render(anchor=False), stamp=3.0))
    assert len(node.pubs['/eye/robot_fix'].sent) == 1              # now stale: nothing new
    assert any('no recent camera pose' in text for _, text in node.logger.lines)


def test_grey_images_are_accepted(node):
    node.subs['/camera_info'](fake_ros.camera_info(K))
    node.subs['/image_raw'](fake_ros.image(render()[:, :, 0], stamp=2.0, encoding='mono8'))
    assert node.pubs['/eye/robot_fix'].last is not None
