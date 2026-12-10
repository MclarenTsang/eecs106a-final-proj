"""perception_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed (B2).

Feeds rendered camera frames to the node and checks what it publishes: message
types, frames, capture-time stamps, the covariance layout the EKF reads, and the
camera body-frame orientation.
"""
import json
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


@pytest.fixture
def node_1s(monkeypatch):
    """A node that forgets the camera pose 1 s after the last anchor (the default keeps it)."""
    mod = fake_ros.load('eye_perception.perception_node', monkeypatch,
                        {'tags_file': TAGS, 'camera_pose_max_age': 1.0})
    return mod.PerceptionNode()


def render(anchor=True, robot=True):
    cfg, robot_tags, anchor_tags, _ = load_tags(TAGS)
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


def test_with_no_anchor_in_view_the_last_camera_pose_is_kept(node):
    node.subs['/camera_info'](fake_ros.camera_info(K))
    node.subs['/image_raw'](fake_ros.image(render(robot=False), stamp=1.0))
    node.subs['/image_raw'](fake_ros.image(render(anchor=False), stamp=200.0))
    assert len(node.pubs['/eye/robot_fix'].sent) == 1              # the anchor was seen 199 s ago
    assert len(node.pubs['/eye/camera_pose'].sent) == 1            # only a seen anchor is published
    assert not any('no recent camera pose' in text for _, text in node.logger.lines)


def test_no_anchor_for_too_long_means_no_fix_and_a_warning(node_1s):
    node = node_1s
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


# --- obstacle grid from box tags (B3) ----------------------------------------------------------

T_BOX_CAM = look_at([0.7, -0.6, 0.75], [0.3, 0.3, 0.0])      # sees anchor 10 and the box at once
BOX_XY = (0.5, 0.4)


def render_box(anchor=True, box=True):
    cfg, _, anchor_tags, boxes = load_tags(TAGS)
    scene = Scene(K)
    if anchor:
        scene.add_tag_world(10, cfg['anchor_tag_size'], T_BOX_CAM, anchor_tags[10])
    if box:
        top = make_T(rot_z(math.radians(30)), [*BOX_XY, boxes[20]['height']])
        scene.add_tag_world(20, cfg['box_tag_size'], T_BOX_CAM, top)
    return scene.render()


def grid_array(msg):
    return np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)


def feed(node, stamp, **what):
    node.subs['/image_raw'](fake_ros.image(render_box(**what), stamp=stamp))


def test_publishes_one_grid_with_the_box_then_waits_then_forgets_it(node):
    grids = node.pubs['/eye/obstacle_grid']
    node.subs['/camera_info'](fake_ros.camera_info(K))

    feed(node, 10.25)                                              # anchor and box
    assert len(grids.sent) == 1
    msg = grids.last
    assert msg.header.frame_id == 'world'
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (10, 250000000)    # capture time
    assert (msg.info.width, msg.info.height, msg.info.resolution) == (80, 60, 0.025)
    assert (msg.info.origin.position.x, msg.info.origin.position.y) == (0.0, 0.0)
    assert len(msg.data) == 80 * 60
    data = grid_array(msg)
    assert set(np.unique(data)) == {-1, 0, 100}
    assert data[int(BOX_XY[1] / 0.025), int(BOX_XY[0] / 0.025)] == 100     # row-major: [iy, ix]
    assert (data == 100).sum() * 0.025 ** 2 == pytest.approx(0.2 * 0.2, rel=0.2)
    ys, xs = np.nonzero(data == 100)
    assert abs((xs.mean() + 0.5) * 0.025 - BOX_XY[0]) < 0.02 and abs((ys.mean() + 0.5) * 0.025 - BOX_XY[1]) < 0.02

    feed(node, 10.35)                                              # 0.1 s later: too soon
    assert len(grids.sent) == 1

    feed(node, 10.85, box=False)                                   # one missed detection: still held
    assert len(grids.sent) == 2
    assert np.array_equal(grid_array(grids.last), data)

    feed(node, 13.0, box=False)                                    # 2.75 s since the box was seen
    assert len(grids.sent) == 3
    assert set(np.unique(grid_array(grids.last))) == {-1, 0}
    assert (grids.last.header.stamp.sec, grids.last.header.stamp.nanosec) == (13, 0)


def test_a_box_seen_between_grids_is_not_lost(node):
    grids = node.pubs['/eye/obstacle_grid']
    node.subs['/camera_info'](fake_ros.camera_info(K))
    feed(node, 5.0, box=False)
    assert set(np.unique(grid_array(grids.last))) == {-1, 0}
    feed(node, 5.2)                                                # seen, but too soon to publish
    assert len(grids.sent) == 1
    feed(node, 5.6, box=False)                                     # next grid: the box is held
    assert (grid_array(grids.last) == 100).sum() > 0


def test_no_grid_without_a_camera_pose(node_1s):
    node = node_1s
    node.subs['/camera_info'](fake_ros.camera_info(K))
    feed(node, 1.0, anchor=False)
    assert node.pubs['/eye/obstacle_grid'].last is None
    feed(node, 2.0, box=False)                                     # an anchor: now there is a pose
    assert len(node.pubs['/eye/obstacle_grid'].sent) == 1
    feed(node, 4.0, anchor=False)                                  # the pose is 2 s old: stale again
    assert len(node.pubs['/eye/obstacle_grid'].sent) == 1


def test_yolo_obstacles_publish_xyz_and_populate_obstacle_grid(monkeypatch):
    import cv2
    from eye_perception.tag_localizer import inv_T
    from eye_perception.yolo_obstacles import YoloDetection

    mod = fake_ros.load('eye_perception.perception_node', monkeypatch, {'tags_file': TAGS})
    pnode = mod.PerceptionNode()

    face = np.array([
        [0.55, 0.35, 0.0], [0.55, 0.55, 0.0],
        [0.55, 0.55, 0.25], [0.55, 0.35, 0.25],
    ])
    T_cam_world = inv_T(T_BOX_CAM)
    rvec, _ = cv2.Rodrigues(T_cam_world[:3, :3])
    uv, _ = cv2.projectPoints(face, rvec, T_cam_world[:3, 3], K, None)
    uv = uv.reshape(-1, 2)
    det_box = (float(uv[:, 0].min()), float(uv[:, 1].min()),
               float(uv[:, 0].max()), float(uv[:, 1].max()))

    class FakeYolo:
        def detect(self, _image):
            return [YoloDetection(box=det_box, confidence=0.95, label='cup')]

    pnode.yolo = FakeYolo()
    pnode.subs['/camera_info'](fake_ros.camera_info(K))
    pnode.subs['/state'](fake_ros.odometry(0.15, 0.45, 0.0))
    pnode.subs['/image_raw'](fake_ros.image(render_box(anchor=True, box=False), stamp=20.0))

    objects = json.loads(pnode.pubs['/eye/objects'].last.data)
    assert objects['stamp'] == 20.0
    assert objects['frame'] == 'world'
    assert [o['label'] for o in objects['objects']] == ['cup']
    assert objects['objects'][0]['radius'] > 0.0

    obs_msg = pnode.pubs['/eye/obstacles'].last
    assert obs_msg is not None
    assert obs_msg.header.frame_id == 'world'
    assert len(obs_msg.poses) == 1
    p = obs_msg.poses[0].position
    assert math.hypot(p.x - 0.55, p.y - 0.45) < 0.20
    assert p.z > 0.05

    grid_msg = pnode.pubs['/eye/obstacle_grid'].last
    assert grid_msg is not None
    data = grid_array(grid_msg)
    assert data[int(p.y / 0.025), int(p.x / 0.025)] == 100


def test_yolo_period_runs_the_detector_at_most_once_per_period(monkeypatch):
    mod = fake_ros.load('eye_perception.perception_node', monkeypatch,
                        {'tags_file': TAGS, 'yolo_period': 1.0})
    pnode = mod.PerceptionNode()
    calls = []

    class CountingYolo:
        def detect(self, _image):
            calls.append(1)
            return []

    pnode.yolo = CountingYolo()
    pnode.subs['/camera_info'](fake_ros.camera_info(K))
    for stamp in (20.0, 20.2, 20.9, 21.0, 21.5, 22.1):
        pnode.subs['/image_raw'](fake_ros.image(render_box(anchor=True, box=False), stamp=stamp))
    assert len(calls) == 3                       # 20.0, 21.0 and 22.1
