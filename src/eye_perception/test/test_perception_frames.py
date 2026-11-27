"""TagPipeline on rendered frames, using the real config/tags.yaml (B2)."""
import math
import os

import numpy as np
import pytest

pytest.importorskip('cv2')

from eye_perception.synthetic import Scene, camera_matrix, look_at  # noqa: E402
from eye_perception.tag_localizer import make_T, rot_z  # noqa: E402
from eye_perception.tag_pipeline import TagPipeline, load_tags, quaternion  # noqa: E402

TAGS = os.path.join(os.path.dirname(__file__), '..', 'config', 'tags.yaml')
K = camera_matrix()
# Reachy-ish: 0.75 m up outside the arena, looking in past anchor 10 at the (0, 0) corner.
# (From the middle of the long side, a 75 deg view sees none of the corner anchors in the
# placeholder tags.yaml; worth remembering when the real anchors are placed, A4.)
T_WORLD_CAM = look_at([0.8, -1.0, 0.75], [0.5, 0.4, 0.0])
ROBOT = np.array([0.6, 0.6, math.radians(80)])           # back tag (2) roughly faces the camera


@pytest.fixture
def setup():
    cfg, robot_tags, anchor_tags = load_tags(TAGS)
    return cfg, robot_tags, anchor_tags, TagPipeline(cfg, robot_tags, anchor_tags)


def frame(cfg, robot_tags, anchor_tags, robot_pose=None, anchors=True, robot_ids=(2,), extra_ids=()):
    scene = Scene(K, dictionary=cfg['dictionary'])
    if anchors:
        scene.add_tag_world(10, cfg['anchor_tag_size'], T_WORLD_CAM, anchor_tags[10])
    if robot_pose is not None:
        T_world_robot = make_T(rot_z(robot_pose[2]), [robot_pose[0], robot_pose[1], 0.0])
        for i in robot_ids:
            scene.add_tag_world(i, cfg['robot_tag_size'], T_WORLD_CAM, T_world_robot @ robot_tags[i])
    for n, i in enumerate(extra_ids):
        scene.add_tag(i, 0.1, make_T(np.diag([1.0, -1.0, -1.0]), [-0.5 + 0.25 * n, -0.25, 1.5]))
    return scene.render()


def test_tags_yaml_loads(setup):
    cfg, robot_tags, anchor_tags, _ = setup
    assert set(robot_tags) == {0, 1, 2, 3, 4}
    assert set(anchor_tags) == {10, 11, 12, 13}
    assert cfg['dictionary'] == 'DICT_5X5_250'


def test_camera_pose_and_fix_from_one_frame(setup):
    cfg, robot_tags, anchor_tags, pipe = setup
    pose = ROBOT
    result = pipe.process(frame(cfg, robot_tags, anchor_tags, pose), 10.0, K)
    assert result.camera is not None
    assert np.linalg.norm(result.camera[:3, 3] - T_WORLD_CAM[:3, 3]) < 0.03
    assert result.fix is not None and result.fix.tag_id == 2
    assert np.hypot(*(result.fix.pose[:2] - pose[:2])) < 0.05
    assert abs(math.remainder(result.fix.pose[2] - pose[2], 2 * math.pi)) < math.radians(3)
    cov = result.fix.cov
    assert cov.shape == (3, 3) and np.all(np.linalg.eigvalsh(cov) > 0)


def test_camera_pose_is_remembered_then_expires(setup):
    cfg, robot_tags, anchor_tags, pipe = setup
    pose = ROBOT
    pipe.process(frame(cfg, robot_tags, anchor_tags), 10.0, K)          # anchors only

    no_anchor = frame(cfg, robot_tags, anchor_tags, pose, anchors=False)
    r = pipe.process(no_anchor, 10.5, K)                                # 0.5 s later: still fresh
    assert r.camera is None and r.fix is not None and not r.stale_camera
    r = pipe.process(no_anchor, 11.6, K)                                # 1.6 s after the anchors
    assert r.fix is None and r.stale_camera


def test_no_camera_pose_ever_means_no_fix(setup):
    cfg, robot_tags, anchor_tags, pipe = setup
    r = pipe.process(frame(cfg, robot_tags, anchor_tags, ROBOT, anchors=False), 1.0, K)
    assert r.fix is None and r.stale_camera


def test_unknown_ids_are_reported_not_used(setup):
    cfg, robot_tags, anchor_tags, pipe = setup
    r = pipe.process(frame(cfg, robot_tags, anchor_tags, extra_ids=(42, 77)), 1.0, K)
    assert r.unknown == {42, 77}
    assert r.ids == {10}


def test_grey_image_works_too(setup):
    cfg, robot_tags, anchor_tags, pipe = setup
    image = frame(cfg, robot_tags, anchor_tags)[:, :, 0]
    assert pipe.process(image, 1.0, K).camera is not None


def _quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@pytest.mark.parametrize('axis_angle', [((0, 0, 1), 0.0), ((0, 0, 1), 0.7), ((1, 0, 0), math.pi),
                                        ((0, 1, 0), math.pi), ((1, 1, 0), math.pi), ((1, 2, 3), 2.5)])
def test_quaternion_matches_the_rotation(axis_angle):
    axis, angle = np.asarray(axis_angle[0], float), axis_angle[1]
    axis /= np.linalg.norm(axis)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(angle) * Kx + (1 - math.cos(angle)) * Kx @ Kx
    q = quaternion(R)
    assert np.isclose(np.linalg.norm(q), 1.0)
    assert np.allclose(_quat_to_R(q), R, atol=1e-12)
