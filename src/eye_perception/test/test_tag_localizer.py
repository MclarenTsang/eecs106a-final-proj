import math

import numpy as np
import pytest

from eye_perception.tag_localizer import (anchor_transform, camera_from_anchor, inv_T, make_T,
                                          robot_from_tag, robot_tag_transform, rot_z)


def looking_camera():
    """A camera 1 m up at (1.5, -0.6), pitched down, looking roughly along world +y."""
    pitch = math.radians(35.0)
    # OpenCV camera frame: x right, y down, z forward.
    forward = np.array([0.0, math.cos(pitch), -math.sin(pitch)])
    right = np.array([1.0, 0.0, 0.0])
    down = np.cross(forward, right)
    return make_T(np.column_stack([right, down, forward]), [1.5, -0.6, 1.0])


def test_inverse_undoes_a_transform():
    T = make_T(rot_z(0.7), [1.0, -2.0, 0.5])
    assert np.allclose(T @ inv_T(T), np.eye(4))


def test_side_tags_face_outward():
    for side, outward in [('front', [1, 0, 0]), ('left', [0, 1, 0]),
                          ('back', [-1, 0, 0]), ('right', [0, -1, 0]), ('top', [0, 0, 1])]:
        T = robot_tag_transform(side, 0.05, 0.25)
        assert np.allclose(T[:3, 2], outward, atol=1e-12), side      # tag z = face normal
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
        if side != 'top':
            assert np.allclose(T[:3, 1], [0, 0, 1], atol=1e-12)      # tag y = up
            assert np.allclose(T[:3, 3], 0.05 * np.array(outward) + [0, 0, 0.25])


def test_camera_pose_recovered_from_a_floor_anchor():
    T_world_cam = looking_camera()
    T_world_tag = anchor_transform(3.0, 2.0, 0.4)
    T_cam_tag = inv_T(T_world_cam) @ T_world_tag             # what the detector would report
    assert np.allclose(camera_from_anchor(T_cam_tag, T_world_tag), T_world_cam)


@pytest.mark.parametrize('side', ['front', 'left', 'back', 'right', 'top'])
def test_robot_pose_recovered_from_any_tag(side):
    T_world_cam = looking_camera()
    x, y, yaw = 1.2, 0.9, 2.1
    T_world_robot = make_T(rot_z(yaw), [x, y, 0.0])
    T_robot_tag = robot_tag_transform(side, 0.05, 0.25)
    T_cam_tag = inv_T(T_world_cam) @ T_world_robot @ T_robot_tag
    assert np.allclose(robot_from_tag(T_world_cam, T_cam_tag, T_robot_tag), [x, y, yaw])
