"""Tag geometry: from "the camera sees tag N here" to "the robot is here in W".

Pure numpy, no ROS, no OpenCV. Every transform is a 4x4 matrix named T_a_b,
which maps points in frame b into frame a (same convention as the labs).

ArUco tag frame: x to the right and y up when you read the tag, z out of the
face toward the viewer.

BASELINE: one tag in, one pose out. The geometry is tested; nothing here has
seen a real image yet.

Still to do (workstream B, see SPEC 6.2):
  TODO fuse every visible tag (weight by pixel size), not just one.
  TODO covariance for the fix: grows with range and with a low camera
       (eye_sim.sensors.Eye.fix_covariance is the model the simulator uses).
  TODO throw out detections whose robot roll/pitch is not near zero.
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
    T_world_robot = T_world_cam @ T_cam_tag @ inv_T(T_robot_tag)
    yaw = math.atan2(T_world_robot[1, 0], T_world_robot[0, 0])
    return np.array([T_world_robot[0, 3], T_world_robot[1, 3], yaw])
