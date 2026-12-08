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
    cfg, robot_tags, anchor_tags, _ = load_tags(TAGS)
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


# A closer camera than T_WORLD_CAM: a 10 cm box tag is only good to about 1 cm within ~1.4 m.
T_BOX_CAM = look_at([0.7, -0.6, 0.75], [0.3, 0.3, 0.0])


def box_frame(cfg, anchor_tags, boxes, pos=(0.5, 0.4), yaw=math.radians(30), anchor=True):
    """Anchor 10 and tag 20 on top of a box standing at pos, turned by yaw."""
    scene = Scene(K, dictionary=cfg['dictionary'])
    if anchor:
        scene.add_tag_world(10, cfg['anchor_tag_size'], T_BOX_CAM, anchor_tags[10])
    T_top = make_T(rot_z(yaw), [pos[0], pos[1], boxes[20]['height']])
    scene.add_tag_world(20, cfg['box_tag_size'], T_BOX_CAM, T_top)
    return scene.render()


def test_box_table_loads(setup):
    boxes = load_tags(TAGS)[3]
    assert set(boxes) == {20, 21}
    assert boxes[20] == {'w': 0.20, 'h': 0.20, 'height': 0.20}
    assert setup[0]['box_tag_size'] == 0.10


@pytest.mark.parametrize('yaw_deg', [0, 30, 200])
def test_box_pose_is_found_within_a_centimetre(setup, yaw_deg):
    cfg, robot_tags, anchor_tags, pipe = setup
    boxes = load_tags(TAGS)[3]
    r = pipe.process(box_frame(cfg, anchor_tags, boxes, yaw=math.radians(yaw_deg)), 1.0, K)
    assert set(r.boxes) == {20} and 20 in r.ids and r.unknown == set()
    T = r.boxes[20]
    assert np.linalg.norm(T[:3, 3] - [0.5, 0.4, 0.0]) < 0.01      # lowered from the top face to the floor
    yaw = math.atan2(T[1, 0], T[0, 0])
    assert abs(math.remainder(yaw - math.radians(yaw_deg), 2 * math.pi)) < math.radians(3)


def test_box_tags_need_a_camera_pose(setup):
    cfg, robot_tags, anchor_tags, pipe = setup
    boxes = load_tags(TAGS)[3]
    r = pipe.process(box_frame(cfg, anchor_tags, boxes, anchor=False), 1.0, K)
    assert r.boxes == {} and r.unknown == set() and r.ids == {20}



def test_joint_fit_uses_corners_from_two_tags():
    import cv2
    from eye_perception.tag_detector import object_points
    from eye_perception.tag_localizer import inv_T, robot_tag_transform
    from eye_perception.tag_pipeline import fit_floor_pose

    K = camera_matrix()
    T_world_cam = look_at([0.4, -1.0, 0.8], [0.6, 0.6, 0.0])
    expected = np.array([0.6, 0.6, 1.1])
    world_robot = make_T(rot_z(expected[2]), [*expected[:2], 0.0])
    view = inv_T(T_world_cam) @ world_robot
    size = 0.08
    tags = []
    for side in ['right', 'top']:
        robot_tag = robot_tag_transform(side, 0.05, 0.25)
        camera_tag = view @ robot_tag
        rvec, _ = cv2.Rodrigues(camera_tag[:3, :3])
        corners, _ = cv2.projectPoints(object_points(size), rvec, camera_tag[:3, 3], K, None)
        tags.append((robot_tag, corners.reshape(4, 2)))
    seed = expected + [0.04, -0.025, -0.12]
    pose, cov = fit_floor_pose(seed, T_world_cam, tags, size, K, None, 1.5, 0.03)
    assert np.allclose(pose, expected, atol=1e-6)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_noisy_multitag_accuracy_and_covariance():
    """Paired noisy corners, known camera: test the actual frame pipeline's fit and covariance."""
    import cv2
    from eye_perception.tag_detector import area_px, object_points
    from eye_perception.tag_localizer import inv_T, robot_tag_transform

    camera = look_at([0.4, -1.0, 0.8], [0.6, 0.6, 0.0])
    expected = np.array([0.6, 0.6, 1.1])
    world_robot = make_T(rot_z(expected[2]), [*expected[:2], 0.0])
    tags = {i: robot_tag_transform(side, 0.05, 0.25)
            for i, side in enumerate(('right', 'top'))}
    ideal = {}
    for i, transform in tags.items():
        camera_tag = inv_T(camera) @ world_robot @ transform
        rvec, _ = cv2.Rodrigues(camera_tag[:3, :3])
        points, _ = cv2.projectPoints(object_points(0.08), rvec, camera_tag[:3, 3], K, None)
        ideal[i] = points.reshape(4, 2)
    cfg = {'dictionary': 'DICT_5X5_250', 'robot_tag_size': 0.08,
           'anchor_tag_size': 0.15, 'robot_tags': {i: {'z': 0.25} for i in tags}}
    pipeline = TagPipeline(cfg, tags, {})
    pipeline.T_world_cam, pipeline.camera_stamp = camera, 0.0
    rng = np.random.default_rng(106)
    fused_errors, largest_errors, mahal = [], [], []
    single_errors = {i: [] for i in tags}
    for _ in range(100):
        noisy = {i: corners + rng.normal(0, 1.5, corners.shape) for i, corners in ideal.items()}
        best_id = max(noisy, key=lambda i: area_px(noisy[i]))
        pipeline.detector.detect = lambda image, found=noisy: found
        fused = pipeline.process(None, 0.0, K).fix
        assert fused is not None
        for i in tags:
            pipeline.detector.detect = lambda image, found={i: noisy[i]}: found
            single = pipeline.process(None, 0.0, K).fix
            assert single is not None
            single_errors[i].append(np.linalg.norm(single.pose[:2] - expected[:2]))
            if i == best_id:
                largest_errors.append(single_errors[i][-1])
        error = fused.pose - expected
        error[2] = math.remainder(error[2], 2 * math.pi)
        fused_errors.append(np.linalg.norm(error[:2]))
        mahal.append(error @ np.linalg.solve(fused.cov, error))
    # Compare the practical largest-tag policy and the best fixed tag over all 100 trials.
    assert np.mean(fused_errors) < min(np.mean(errors) for errors in single_errors.values())
    assert np.mean(fused_errors) < np.mean(largest_errors)
    assert 1.5 <= np.mean(mahal) <= 6.0


def test_moving_camera_uses_recent_yaw_about_measured_pivot():
    from eye_perception.tag_pipeline import TagPipeline

    pipeline = TagPipeline({'dictionary': 'DICT_5X5_250', 'robot_tag_size': 0.08,
                            'anchor_tag_size': 0.15, 'robot_tags': {}},
                           {}, {}, moving_camera=True, pan_pivot=[0.4, -0.6])
    pipeline.T_world_cam = make_T(np.eye(3), [0.5, -0.6, 0.75])
    pipeline.camera_stamp = 10.0
    pipeline.anchor_yaw = 0.0
    assert pipeline.camera_pose(10.4) is None
    turned = pipeline.camera_pose(10.4, np.pi / 2)
    assert np.allclose(turned[:3, 3], [0.4, -0.5, 0.75])
    assert np.allclose(turned[:3, :3], rot_z(np.pi / 2))
    assert pipeline.camera_pose(11.1, np.pi / 2) is None


def test_a_robot_tag_can_have_its_own_size():
    # tag 2 drawn by hand at 9.1 cm while the rest are 8 cm: with its own size the fix is right,
    # with the shared size it comes out too close to the camera
    import copy
    cfg, robot_tags, anchor_tags, _ = load_tags(TAGS)
    T_world_robot = make_T(rot_z(ROBOT[2]), [ROBOT[0], ROBOT[1], 0.0])
    scene = Scene(K, dictionary=cfg['dictionary'])
    scene.add_tag_world(10, cfg['anchor_tag_size'], T_WORLD_CAM, anchor_tags[10])
    scene.add_tag_world(2, 0.091, T_WORLD_CAM, T_world_robot @ robot_tags[2])
    image = scene.render()

    shared = TagPipeline(cfg, robot_tags, anchor_tags).process(image, 10.0, K).fix
    own_cfg = copy.deepcopy(cfg)
    own_cfg['robot_tags'][2]['size'] = 0.091
    own = TagPipeline(own_cfg, robot_tags, anchor_tags).process(image, 10.0, K).fix
    assert np.hypot(*(own.pose[:2] - ROBOT[:2])) < 0.03
    assert np.hypot(*(shared.pose[:2] - ROBOT[:2])) > 0.06
