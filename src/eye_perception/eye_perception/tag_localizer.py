"""Tag geometry: from "the camera sees tag N here" to "the robot is here in W".

Pure numpy, no ROS, no OpenCV. Every transform is a 4x4 matrix named T_a_b,
which maps points in frame b into frame a (same convention as the labs).

ArUco tag frame: x to the right and y up when you read the tag, z out of the
face toward the viewer.

BASELINE (B2): the camera pose averages every visible anchor whose solve leaves
the camera upright, weighted by pixel area. The robot fix comes from the single
biggest robot tag whose solve leaves the robot upright. Tested on synthetic images (test_tag_detector.py,
test_tag_pipeline.py); not yet on real ones.

Still to do (workstream B, see SPEC 6.2):
  TODO B4: fuse every visible robot tag (weight by pixel size), not just the biggest.
  TODO B4: a covariance from the actual measurement. fix_covariance() is the
       simulator's model, used as a stand-in until then.
"""
import math

import numpy as np

SIDE_YAW = {'front': 0.0, 'left': math.pi / 2, 'back': math.pi, 'right': -math.pi / 2}


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def robot_tag_transform(side, offset, z):
    """T_robot_tag for a tag on the tag cube.

    side    'front' | 'left' | 'back' | 'right' | 'top'
    offset  metres from the robot centre out to the tag face (ignored for 'top')
    z       height of the tag centre above the floor
    """
    if side == 'top':
        return make_T(np.eye(3), [0.0, 0.0, z])              # tag x = robot forward
    # Front tag: tag z = robot x (forward), tag y = robot z (up), so tag x = robot y.
    front = make_T(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), [offset, 0.0, z])
    return make_T(rot_z(SIDE_YAW[side]), np.zeros(3)) @ front


def anchor_transform(x, y, yaw):
    """T_world_tag for an anchor tag lying flat on the floor, tag x at `yaw` in W."""
    return make_T(rot_z(yaw), [x, y, 0.0])


def camera_from_anchor(T_cam_tag, T_world_tag):
    """Camera pose in W, from one floor anchor tag."""
    return T_world_tag @ inv_T(T_cam_tag)


def robot_from_tag(T_world_cam, T_cam_tag, T_robot_tag):
    """Robot pose (x, y, yaw) in W, from one tag on the robot."""
    return planar_pose(robot_transform(T_world_cam, T_cam_tag, T_robot_tag))


def robot_transform(T_world_cam, T_cam_tag, T_robot_tag):
    """T_world_robot, full 3D, from one tag on the robot."""
    return T_world_cam @ T_cam_tag @ inv_T(T_robot_tag)


def planar_pose(T):
    """(x, y, yaw) of a 4x4 transform, yaw = heading of its x axis in the floor plane."""
    return np.array([T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0])])


def tilt(T):
    """Angle (rad) between the frame's z axis and world up. 0 for a robot on a flat floor."""
    return math.acos(float(np.clip(T[2, 2], -1.0, 1.0)))


def mean_transform(transforms, weights):
    """Weighted average of rigid transforms: mean translation, chordal mean rotation (SVD)."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    t = sum(wi * T[:3, 3] for wi, T in zip(w, transforms))
    M = sum(wi * T[:3, :3] for wi, T in zip(w, transforms))
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt     # nearest rotation, det +1
    return make_T(R, t)


def camera_roll(T_world_cam):
    """Roll of the camera about its view axis (rad): 0 when world up is straight up in the
    image, pi when the camera is upside down. T_world_cam is in the OpenCV optical frame."""
    up_x, up_y = T_world_cam[2, 0], T_world_cam[2, 1]       # world z along the image's x and y
    return math.atan2(up_x, -up_y)


def camera_from_anchors(seen, max_roll=math.radians(45.0)):
    """Camera pose in W from every anchor in view.

    seen      list of (candidates, T_world_tag, weight). candidates is one T_cam_tag or a list
              of them, best first (tag_detector.tag_poses). weight = the tag's pixel area works
              well, because a bigger tag in the image gives a better solve.
    max_roll  reject solves that roll the camera further than this. A small or far floor tag
              can solve to its mirror pose (the planar PnP ambiguity), which shows up as an
              upside-down camera, so the next candidate gets a turn. Reachy's camera stays
              level, so a big roll is never real.
    Returns T_world_cam, or None if no anchor gives an upright camera.
    """
    poses, weights = [], []
    for candidates, T_world_tag, weight in seen:
        if isinstance(candidates, np.ndarray) and candidates.shape == (4, 4):
            candidates = [candidates]
        for T_cam_tag in candidates:
            T = camera_from_anchor(T_cam_tag, T_world_tag)
            if abs(camera_roll(T)) <= max_roll:
                poses.append(T)
                weights.append(weight)
                break
    if not poses:
        return None
    return mean_transform(poses, weights)


def best_robot_fix(T_world_cam, seen, max_tilt=math.radians(20.0)):
    """Robot fix from the biggest robot tag that gives an upright robot.

    seen      list of (tag_id, candidates, T_robot_tag, weight). candidates is one T_cam_tag
              or a list of them, best first (tag_detector.tag_poses): a small tag can solve
              to its mirror pose (the planar PnP ambiguity), which shows up as a tipped-over
              robot, so the next candidate gets a turn.
    max_tilt  reject solves that tip the robot further than this off vertical.
    Returns (tag_id, (x, y, yaw)), or None if no tag passes.
    """
    for tag_id, candidates, T_robot_tag, _ in sorted(seen, key=lambda s: -s[3]):
        if isinstance(candidates, np.ndarray) and candidates.shape == (4, 4):
            candidates = [candidates]
        for T_cam_tag in candidates:
            T = robot_transform(T_world_cam, T_cam_tag, T_robot_tag)
            if tilt(T) <= max_tilt:
                return tag_id, planar_pose(T)
    return None


def fix_covariance(cam_xyz, robot_xy, tag_z, tag_size, focal_px,
                   pixel_noise=1.5, heading_noise=math.radians(2.0)):
    """3x3 covariance of (x, y, yaw) for a fix at robot_xy seen from a camera at cam_xyz.

    Same model as the simulator (eye_sim.sensors.Eye.fix_covariance, SPEC 6.2): range error
    grows like (d^2 + h^2) / (h f), so a low camera is much worse. A stand-in until B4
    replaces it with an uncertainty from the measurement itself.
    """
    d_vec = np.asarray(robot_xy, dtype=float) - np.asarray(cam_xyz[:2], dtype=float)
    d = float(np.hypot(*d_vec))
    h = max(abs(cam_xyz[2] - tag_z), tag_size)
    sigma_range = max(pixel_noise * (d * d + h * h) / (h * focal_px), 0.002)
    sigma_cross = max(pixel_noise * math.hypot(d, h) / focal_px, 0.002)
    sigma_th = heading_noise * (1.0 + d)
    c, s = d_vec / max(d, 1e-9)
    rot = np.array([[c, -s], [s, c]])
    cov = np.zeros((3, 3))
    cov[:2, :2] = rot @ np.diag([sigma_range ** 2, sigma_cross ** 2]) @ rot.T
    cov[2, 2] = sigma_th ** 2
    return cov


# Camera body frame for /eye/camera_pose: x along the optical axis (where it looks), y left,
# z up, the same convention as the simulator. Columns are the body axes in OpenCV camera axes.
R_CV_BODY = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def camera_body(T_world_cam):
    """T_world_cam (OpenCV optical frame) -> the same pose with x forward, y left, z up."""
    return make_T(T_world_cam[:3, :3] @ R_CV_BODY, T_world_cam[:3, 3])
