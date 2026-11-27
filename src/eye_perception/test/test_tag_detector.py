"""tag_detector on synthetic images: known pose in, the same pose back out (B2)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from eye_perception.synthetic import Scene, camera_matrix, look_at  # noqa: E402
from eye_perception.tag_detector import (Detector, area_px, detect, get_dictionary,  # noqa: E402
                                         object_points, tag_pose)
from eye_perception.tag_localizer import inv_T, make_T, rot_z  # noqa: E402

K = camera_matrix()


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def facing(distance, yaw=0.0, pitch=0.0, roll=0.0, offset=(0.0, 0.0)):
    """T_cam_tag: tag `distance` m in front of the camera, facing it, then turned by the angles.

    A tag facing the camera has its z axis pointing back at it: tag z = -camera z,
    tag y (up) = -camera y (camera y points down), tag x = camera x.
    """
    face = np.diag([1.0, -1.0, -1.0])
    R = face @ rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)
    return make_T(R, [offset[0], offset[1], distance])


def angle_between(R1, R2):
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return math.acos(float(np.clip(c, -1.0, 1.0)))


def render_one(tag_id, size, T_cam_tag):
    scene = Scene(K)
    scene.add_tag(tag_id, size, T_cam_tag)
    return scene.render()


def test_unknown_dictionary_is_rejected():
    with pytest.raises(ValueError):
        get_dictionary('DICT_NOPE')
    with pytest.raises(ValueError):
        get_dictionary('CORNER_REFINE_SUBPIX')        # an int attribute, but not a dictionary


def test_blank_image_finds_nothing():
    assert detect(np.full((720, 1280, 3), 120, np.uint8)) == {}


def test_finds_the_id_and_reports_corners_in_aruco_order():
    image = render_one(7, 0.15, facing(1.0))
    found = detect(image)
    assert set(found) == {7}
    c = found[7]
    # Facing the camera upright: top-left, top-right, bottom-right, bottom-left in the image.
    assert c[0, 0] < c[1, 0] and c[3, 0] < c[2, 0]          # left corners left of right ones
    assert c[0, 1] < c[3, 1] and c[1, 1] < c[2, 1]          # top corners above bottom ones
    # 0.15 m at 1 m with f = 828 px is about 124 px across.
    assert area_px(c) == pytest.approx((828 * 0.15) ** 2, rel=0.05)


def test_object_points_match_the_tag_frame():
    p = object_points(0.2)
    assert np.allclose(p[0], [-0.1, 0.1, 0.0])               # top-left: -x, +y
    assert np.allclose(p[2], [0.1, -0.1, 0.0])               # bottom-right: +x, -y


@pytest.mark.parametrize('size, T', [
    (0.15, facing(1.0)),                                  # dead centre: OpenCV 4.5.4's IPPE fails here
    (0.15, facing(1.5, yaw=math.radians(35))),
    (0.15, facing(1.5, pitch=math.radians(-50), offset=(0.3, 0.2))),
    (0.15, facing(1.2, yaw=math.radians(-25), pitch=math.radians(30), roll=math.radians(60),
                  offset=(-0.25, 0.1))),
    (0.08, facing(0.8, yaw=math.radians(40), pitch=math.radians(20))),
])
def test_pose_recovered_within_1cm_and_1deg(size, T):
    image = render_one(3, size, T)
    found = detect(image)
    assert 3 in found
    est = tag_pose(found[3], size, K)
    assert est is not None
    assert np.linalg.norm(est[:3, 3] - T[:3, 3]) < 0.01
    assert math.degrees(angle_between(est[:3, :3], T[:3, :3])) < 1.0


def test_far_tilted_tag_within_1pct_of_range():
    """15 cm tag at 2 m tilted 50 deg is only ~60 x 45 px: range error is a fraction of a
    pixel of corner error, so it scales with distance. Measured ~0.6 % here."""
    T = facing(2.0, pitch=math.radians(-50), offset=(0.3, 0.2))
    est = tag_pose(detect(render_one(3, 0.15, T))[3], 0.15, K)
    assert np.linalg.norm(est[:3, 3] - T[:3, 3]) < 0.01 * np.linalg.norm(T[:3, 3])
    assert math.degrees(angle_between(est[:3, :3], T[:3, :3])) < 1.0


def test_both_ambiguous_poses_are_returned_best_first():
    """A small tilted tag: the mirror solve reprojects almost as well, so it is kept as a
    fallback, ranked second."""
    from eye_perception.tag_detector import tag_poses

    T = facing(1.0, yaw=math.radians(25), offset=(0.2, 0.0))
    poses = tag_poses(detect(render_one(4, 0.08, T))[4], 0.08, K)
    assert len(poses) >= 2
    errs = [e for _, e in poses]
    assert errs == sorted(errs)
    assert math.degrees(angle_between(poses[0][0][:3, :3], T[:3, :3])) < 1.0


def test_zero_distortion_is_the_same_as_none():
    corners = Detector().detect(render_one(1, 0.15, facing(1.3, yaw=0.4)))[1]
    assert np.allclose(tag_pose(corners, 0.15, K), tag_pose(corners, 0.15, K, np.zeros(5)))
    assert np.allclose(tag_pose(corners, 0.15, K), tag_pose(corners, 0.15, K, []))


def test_several_tags_in_one_image():
    scene = Scene(K)
    poses = {10: facing(1.5, offset=(-0.4, 0.0)), 11: facing(1.5, offset=(0.4, 0.0)),
             2: facing(1.0, yaw=0.5, offset=(0.0, 0.25))}
    for i, T in poses.items():
        scene.add_tag(i, 0.15 if i >= 10 else 0.08, T)
    found = detect(scene.render())
    assert set(found) == set(poses)


def test_duplicate_id_keeps_the_bigger_tag():
    scene = Scene(K)
    scene.add_tag(5, 0.08, facing(1.6, offset=(-0.3, 0.0)))
    scene.add_tag(5, 0.15, facing(1.0, offset=(0.15, 0.0)))   # nearer and bigger
    c = detect(scene.render())[5]
    est = tag_pose(c, 0.15, K)
    assert est[2, 3] == pytest.approx(1.0, abs=0.01)


def test_camera_pose_from_a_rendered_floor_tag():
    """Floor tag seen by a camera 0.75 m up: the recovered camera pose matches the real one."""
    from eye_perception.tag_localizer import anchor_transform, camera_from_anchor

    T_world_cam = look_at([0.5, -1.0, 0.75], [0.6, 0.3, 0.0])
    T_world_tag = anchor_transform(0.6, 0.2, math.radians(15))
    T_cam_tag = inv_T(T_world_cam) @ T_world_tag
    found = detect(render_one(10, 0.15, T_cam_tag))
    est = camera_from_anchor(tag_pose(found[10], 0.15, K), T_world_tag)
    assert np.linalg.norm(est[:3, 3] - T_world_cam[:3, 3]) < 0.02
    assert math.degrees(angle_between(est[:3, :3], T_world_cam[:3, :3])) < 1.0
