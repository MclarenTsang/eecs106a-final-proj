"""Frame-level logic: anchors -> camera pose, robot tags -> robot fix (B2)."""
import math

import numpy as np
import pytest

from eye_perception.tag_localizer import (R_CV_BODY, anchor_transform, best_robot_fix, camera_body,
                                          camera_from_anchor, camera_from_anchors, camera_roll,
                                          fix_covariance, inv_T, make_T, mean_transform,
                                          planar_pose, robot_tag_transform, rot_z, tilt)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def look_at(eye, target):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return make_T(np.column_stack([x, np.cross(z, x), z]), eye)


T_WORLD_CAM = look_at([1.5, -0.6, 0.75], [1.4, 1.0, 0.0])


def test_mean_of_one_transform_is_itself():
    T = make_T(rot_z(0.4) @ rot_x(0.2), [1.0, 2.0, 0.3])
    assert np.allclose(mean_transform([T], [3.0]), T)


def test_mean_rotation_is_between_the_inputs():
    A, B = make_T(rot_z(0.0), [0, 0, 0]), make_T(rot_z(0.2), [1, 0, 0])
    M = mean_transform([A, B], [1.0, 1.0])
    assert planar_pose(M)[2] == pytest.approx(0.1, abs=1e-9)
    assert M[0, 3] == pytest.approx(0.5)
    assert np.isclose(np.linalg.det(M[:3, :3]), 1.0)
    # Weights pull toward the heavier one.
    assert planar_pose(mean_transform([A, B], [1.0, 3.0]))[2] > 0.1


def test_camera_from_several_anchors_agrees_and_weights_the_better_one():
    anchors = [anchor_transform(1.0, 1.0, 0.0), anchor_transform(2.0, 1.2, 0.5)]
    seen = [(inv_T(T_WORLD_CAM) @ Tw, Tw, 1.0) for Tw in anchors]
    assert np.allclose(camera_from_anchors(seen), T_WORLD_CAM)
    assert camera_from_anchors([]) is None

    # Nudge one anchor's measurement 5 cm: a tiny weight on it barely moves the answer.
    bad = make_T(np.eye(3), [0.05, 0.0, 0.0]) @ seen[1][0]
    est = camera_from_anchors([seen[0], (bad, anchors[1], 0.01)])
    assert np.linalg.norm(est[:3, 3] - T_WORLD_CAM[:3, 3]) < 0.002


def mirror_solve(T_cam_tag):
    """The other planar-PnP solution: the tag's normal reflected about the ray to the tag."""
    ray = T_cam_tag[:3, 3] / np.linalg.norm(T_cam_tag[:3, 3])
    half_turn_about_ray = 2.0 * np.outer(ray, ray) - np.eye(3)
    return make_T(half_turn_about_ray @ T_cam_tag[:3, :3] @ rot_z(math.pi), T_cam_tag[:3, 3])


def test_a_mirror_anchor_solve_is_skipped_for_the_next_candidate():
    Tw = anchor_transform(1.0, 1.0, 0.0)
    T_good = inv_T(T_WORLD_CAM) @ Tw
    T_flip = mirror_solve(T_good)
    assert camera_roll(T_WORLD_CAM) == pytest.approx(0.0, abs=1e-9)
    # The mirror solve puts the camera upside down, far from where it is.
    wrong = camera_from_anchor(T_flip, Tw)
    assert abs(camera_roll(wrong)) > math.radians(150)
    assert np.linalg.norm(wrong[:3, 3] - T_WORLD_CAM[:3, 3]) > 1.0

    assert camera_from_anchors([(T_flip, Tw, 1.0)]) is None
    assert np.allclose(camera_from_anchors([([T_flip, T_good], Tw, 1.0)]), T_WORLD_CAM)
    # A mirrored anchor is left out of the average, however big it is in the image.
    Tw2 = anchor_transform(2.0, 1.2, 0.5)
    seen = [(T_flip, Tw, 5.0), (inv_T(T_WORLD_CAM) @ Tw2, Tw2, 1.0)]
    assert np.allclose(camera_from_anchors(seen), T_WORLD_CAM)


def robot_seen(pose, side, weight=1.0, tag_id=0, offset=0.05, z=0.25):
    T_world_robot = make_T(rot_z(pose[2]), [pose[0], pose[1], 0.0])
    T_robot_tag = robot_tag_transform(side, offset, z)
    T_cam_tag = inv_T(T_WORLD_CAM) @ T_world_robot @ T_robot_tag
    return tag_id, T_cam_tag, T_robot_tag, weight


def test_best_fix_recovers_the_robot_pose():
    pose = np.array([1.2, 0.9, 0.7])
    tag_id, est = best_robot_fix(T_WORLD_CAM, [robot_seen(pose, 'back', tag_id=2)])
    assert tag_id == 2
    assert np.allclose(est, pose)


def test_best_fix_prefers_the_biggest_tag():
    pose = np.array([1.2, 0.9, 0.7])
    small = robot_seen(pose + [0.3, 0, 0], 'left', weight=100.0, tag_id=1)   # wrong pose, small
    big = robot_seen(pose, 'back', weight=900.0, tag_id=2)
    assert best_robot_fix(T_WORLD_CAM, [small, big])[0] == 2


def test_a_tipped_over_solve_is_skipped_for_the_next_candidate():
    pose = np.array([1.2, 0.9, 0.7])
    tag_id, T_good, T_robot_tag, w = robot_seen(pose, 'back')
    # The mirror solve: tag flipped about its own x axis by 40 degrees -> robot tips over.
    T_flip = T_good @ make_T(rot_x(math.radians(40)), np.zeros(3))
    assert best_robot_fix(T_WORLD_CAM, [(0, T_flip, T_robot_tag, w)]) is None
    _, est = best_robot_fix(T_WORLD_CAM, [(0, [T_flip, T_good], T_robot_tag, w)])
    assert np.allclose(est, pose)


def test_tilt():
    assert tilt(np.eye(4)) == pytest.approx(0.0)
    assert tilt(make_T(rot_x(0.3), np.zeros(3))) == pytest.approx(0.3)


def test_covariance_matches_the_simulator_model():
    from eye_sim.sensors import Eye, EyeParams

    p = EyeParams()
    eye = Eye(p, None, np.random.default_rng(0))         # the world is only used for line of sight
    robot_xy = np.array([1.1, 1.3])
    ours = fix_covariance([eye.xy[0], eye.xy[1], p.height], robot_xy, p.tag_z, p.tag_size, p.focal_px,
                          pixel_noise=p.pixel_noise, heading_noise=p.heading_noise)
    assert np.allclose(ours, eye.fix_covariance(robot_xy))


def test_covariance_is_longer_along_the_viewing_ray():
    cov = fix_covariance([0.0, 0.0, 0.75], [2.0, 0.0], 0.25, 0.08, 828.0)
    assert cov[0, 0] > cov[1, 1] > 0.0                    # range (x here) worse than cross-range
    assert np.allclose(cov, cov.T)


def test_camera_body_frame_points_x_along_the_view():
    body = camera_body(T_WORLD_CAM)
    assert np.allclose(body[:3, 0], T_WORLD_CAM[:3, 2])       # body x = optical z (forward)
    assert body[2, 2] > 0.0                                  # body z points up-ish
    assert np.isclose(np.linalg.det(R_CV_BODY), 1.0)


def test_end_to_end_on_a_rendered_frame():
    """Two floor anchors and a robot tag rendered into one image -> camera pose and fix."""
    pytest.importorskip('cv2')
    from eye_perception.synthetic import Scene, camera_matrix
    from eye_perception.tag_detector import Detector, area_px, tag_pose, tag_poses

    K = camera_matrix()
    anchors = {10: anchor_transform(1.2, 0.6, 0.0), 11: anchor_transform(1.8, 0.7, math.radians(30))}
    robot_pose = np.array([1.5, 1.1, math.radians(100)])
    T_world_robot = make_T(rot_z(robot_pose[2]), [robot_pose[0], robot_pose[1], 0.0])
    robot_tag = robot_tag_transform('back', 0.05, 0.25)       # back face points at the camera

    scene = Scene(K)
    for i, Tw in anchors.items():
        scene.add_tag_world(i, 0.15, T_WORLD_CAM, Tw)
    scene.add_tag_world(2, 0.08, T_WORLD_CAM, T_world_robot @ robot_tag)
    found = Detector().detect(scene.render())
    assert {10, 11, 2} <= set(found)

    seen = [(tag_pose(found[i], 0.15, K), Tw, area_px(found[i])) for i, Tw in anchors.items()]
    T_world_cam = camera_from_anchors(seen)
    assert np.linalg.norm(T_world_cam[:3, 3] - T_WORLD_CAM[:3, 3]) < 0.03

    cands = [T for T, _ in tag_poses(found[2], 0.08, K)]
    tag_id, est = best_robot_fix(T_world_cam, [(2, cands, robot_tag, area_px(found[2]))])
    assert tag_id == 2
    assert np.hypot(*(est[:2] - robot_pose[:2])) < 0.05     # B2's hardware target is ~5 cm
    assert abs(math.remainder(est[2] - robot_pose[2], 2 * math.pi)) < math.radians(3)
