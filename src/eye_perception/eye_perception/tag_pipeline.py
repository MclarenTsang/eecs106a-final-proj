"""One camera frame in, camera pose and robot fix out (B2). No ROS: perception_node wraps it.

    pipeline = TagPipeline(*load_tags('config/tags.yaml')[:3])
    result = pipeline.process(image, stamp, K, dist)
    result.camera   T_world_cam (OpenCV optical frame) if an anchor was seen in THIS frame
    result.fix      Fix(tag_id, pose=(x, y, yaw), cov=3x3) or None
    result.boxes    {id: T_world_box} for the box tags seen, once a camera pose is known (B3)

A fixed camera can reuse its last anchor solve briefly. A moving camera needs
fresh yaw telemetry and a measured pivot to bridge a short anchor dropout.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml

from eye_perception.tag_detector import Detector, area_px, object_points, tag_pose, tag_poses
from eye_perception.tag_localizer import (anchor_transform, best_robot_fix, camera_from_anchors,
                                          fix_covariance, inv_T, robot_tag_transform, rot_z)


def load_tags(path):
    """Read tags.yaml into (cfg, {id: T_robot_tag}, {id: T_world_tag}, {id: {w, h, height}})."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    robot = {int(i): robot_tag_transform(t['side'], t.get('offset', cfg['robot_tag_offset']), t['z'])
             for i, t in cfg['robot_tags'].items()}
    anchors = {int(i): anchor_transform(t['x'], t['y'], t['yaw'])
               for i, t in cfg['anchor_tags'].items()}
    return cfg, robot, anchors, box_table(cfg)


def box_table(cfg):
    """The box tags of tags.yaml: {id: {'w', 'h', 'height'}} in metres. Empty if it has none."""
    return {int(i): {k: float(v) for k, v in b.items()}
            for i, b in (cfg.get('box_tags') or {}).items()}


@dataclass
class Fix:
    tag_id: int
    pose: np.ndarray            # (x, y, yaw) in W
    cov: np.ndarray             # 3x3 over (x, y, yaw)


@dataclass
class FrameResult:
    camera: np.ndarray = None   # T_world_cam from this frame's anchors, or None
    fix: Fix = None
    ids: set = field(default_factory=set)      # every known tag id detected this frame
    unknown: set = field(default_factory=set)  # detected ids that are not in tags.yaml
    stale_camera: bool = False  # robot tags seen but no usable camera pose
    boxes: dict = field(default_factory=dict)  # {id: T_world_box} for the box tags seen
    corners: dict = field(default_factory=dict)


def fit_floor_pose(initial, T_world_cam, tags, size, K, dist, pixel_noise, heading_noise):
    """Fit planar robot pose to all observed corners and estimate its covariance.

    `size` is one tag size for all of them, or a list with one size per tag in `tags`.
    """
    if not tags:
        return None
    sizes = [size] * len(tags) if np.isscalar(size) else list(size)
    points = np.concatenate([object_points(s) @ T[:3, :3].T + T[:3, 3]
                             for (T, _), s in zip(tags, sizes)])
    observed = np.concatenate([pixels for _, pixels in tags])
    T_cam_world = inv_T(T_world_cam)
    rotation, _ = cv2.Rodrigues(T_cam_world[:3, :3])

    def residual(pose):
        world = points @ rot_z(pose[2]).T + [pose[0], pose[1], 0.0]
        depth = world @ T_cam_world[2, :3] + T_cam_world[2, 3]
        if np.any(depth <= 0):
            return None
        projected, _ = cv2.projectPoints(world, rotation, T_cam_world[:3, 3], K, dist)
        return (observed - projected.reshape(-1, 2)).ravel()

    def linearize(pose, error):
        step = 1e-5
        columns = [residual(pose + change) for change in np.eye(3) * step]
        if any(column is None for column in columns):
            return None
        jacobian = (error[:, None] - np.column_stack(columns)) / step
        # Robustly downweight whole tags with inconsistent corners.
        tag_rms = np.sqrt(np.mean(error.reshape(-1, 8) ** 2, axis=1))
        weight = np.repeat(np.minimum(1.0, 3 * pixel_noise / np.maximum(tag_rms, 1e-9)), 8)
        return jacobian * np.sqrt(weight[:, None]), error * np.sqrt(weight)

    pose = initial.copy()
    for _ in range(8):
        error = residual(pose)
        if error is None:
            return None
        system = linearize(pose, error)
        if system is None:
            return None
        J, e = system
        delta, _, rank, _ = np.linalg.lstsq(J, e, rcond=1e-6)
        if rank < 3:
            return None
        pose += delta
        if np.linalg.norm(delta) < 1e-6:
            break
    error = residual(pose)
    if error is None:
        return None
    system = linearize(pose, error)
    if system is None:
        return None
    J, e = system
    if np.max(np.abs(pose[:2] - initial[:2])) > 0.15:
        return None
    if np.linalg.cond(J) > 1e6:
        return None
    variance = max(pixel_noise ** 2, float(e @ e) / (len(e) - 3))
    cov = variance * np.linalg.inv(J.T @ J)
    cov = (cov + cov.T) / 2 + np.diag([0.002 ** 2, 0.002 ** 2, heading_noise ** 2])
    pose[2] = math.remainder(pose[2], 2 * math.pi)
    return pose, cov


class TagPipeline:

    def __init__(self, cfg, robot_tags, anchor_tags, camera_pose_max_age=1.0,
                 max_tilt=math.radians(20.0), pixel_noise=1.5, heading_noise=math.radians(2.0),
                 max_camera_roll=math.radians(45.0), moving_camera=False, pan_pivot=None,
                 solver='numpy'):
        self.cfg = cfg
        self.solver = solver            # tag pose solver: 'numpy' (planar_pnp, default) or 'opencv'
        self.robot_tags = robot_tags
        self.anchor_tags = anchor_tags
        self.robot_size = float(cfg['robot_tag_size'])
        # a robot tag can have its own `size` (e.g. a hand-drawn one), otherwise robot_tag_size
        self.robot_sizes = {int(i): float(t.get('size', self.robot_size))
                            for i, t in cfg['robot_tags'].items()}
        self.anchor_size = float(cfg['anchor_tag_size'])
        self.tag_z = {int(i): float(t['z']) for i, t in cfg['robot_tags'].items()}
        self.box_tags = box_table(cfg)
        self.box_size = cfg.get('box_tag_size')        # absent in a tags.yaml with no boxes
        self.detector = Detector(cfg['dictionary'])
        self.camera_pose_max_age = camera_pose_max_age
        self.max_tilt = max_tilt
        self.pixel_noise = max(float(pixel_noise), 1e-3)
        self.heading_noise = heading_noise
        self.max_camera_roll = max_camera_roll
        self.T_world_cam = None
        self.camera_stamp = self.anchor_yaw = None
        self.moving_camera = moving_camera
        self.pan_pivot = None if pan_pivot is None else np.asarray(pan_pivot, dtype=float)

    def camera_pose(self, stamp, head_yaw=None):
        """The remembered camera pose, or None if there is none or it is too old.

        camera_pose_max_age 0 means it never gets too old: the last pose is used until an
        anchor is seen again."""
        if self.T_world_cam is None or stamp < self.camera_stamp:
            return None
        if 0 < self.camera_pose_max_age < stamp - self.camera_stamp:
            return None
        if self.camera_stamp == stamp or not self.moving_camera:
            return self.T_world_cam
        if self.pan_pivot is None or self.anchor_yaw is None or head_yaw is None:
            return None
        rotation = rot_z(head_yaw - self.anchor_yaw)
        cam = self.T_world_cam.copy()
        cam[:3, :3] = rotation @ cam[:3, :3]
        cam[:2, 3] = self.pan_pivot + rotation[:2, :2] @ (cam[:2, 3] - self.pan_pivot)
        return cam

    def process(self, image, stamp, K, dist=None, head_yaw=None):
        """image BGR or grey; stamp the capture time in seconds; K, dist from /camera_info."""
        found = self.detector.detect(image)
        out = FrameResult(corners=found)
        out.unknown = {i for i in found if i not in self.anchor_tags and i not in self.robot_tags
                       and i not in self.box_tags}
        out.ids = set(found) - out.unknown

        anchors = []
        for i in found.keys() & self.anchor_tags.keys():
            cands = [T for T, _ in tag_poses(found[i], self.anchor_size, K, dist, self.solver)]
            if cands:
                anchors.append((cands, self.anchor_tags[i], area_px(found[i])))
        T_world_cam = camera_from_anchors(anchors, self.max_camera_roll)
        if T_world_cam is not None:
            self.T_world_cam, self.camera_stamp = T_world_cam, stamp
            self.anchor_yaw = head_yaw
            out.camera = T_world_cam

        cam = self.camera_pose(stamp, head_yaw)
        for i in found.keys() & self.box_tags.keys():
            T = tag_pose(found[i], self.box_size, K, dist, self.solver)
            if T is not None and cam is not None:
                T_world_box = cam @ T
                T_world_box[2, 3] -= self.box_tags[i]['height']   # the tag is on the top face
                out.boxes[i] = T_world_box

        robots = []
        for i in found.keys() & self.robot_tags.keys():
            cands = [T for T, _ in tag_poses(found[i], self.robot_sizes[i], K, dist, self.solver)]
            if cands:
                robots.append((i, cands, self.robot_tags[i], area_px(found[i])))
        if not robots:
            return out
        if cam is None:
            out.stale_camera = True
            return out
        best = best_robot_fix(cam, robots, self.max_tilt)
        if best is None:
            return out
        tag_id, pose = best
        fitted = fit_floor_pose(pose, cam,
                                [(self.robot_tags[i], found[i]) for i, *_ in robots],
                                [self.robot_sizes[i] for i, *_ in robots],
                                np.asarray(K, dtype=float), dist,
                                self.pixel_noise, self.heading_noise)
        if fitted is not None:
            pose, cov = fitted
        else:
            cov = fix_covariance(cam[:3, 3], pose[:2], self.tag_z[tag_id], self.robot_sizes[tag_id],
                                 float(np.asarray(K)[0, 0]), self.pixel_noise, self.heading_noise)
        if self.moving_camera and out.camera is None:
            dx, dy = pose[:2] - self.pan_pivot
            yaw_jac = np.array([-dy, dx, 1.0])
            cov += math.radians(4) ** 2 * np.outer(yaw_jac, yaw_jac)
        out.fix = Fix(tag_id, pose, cov)
        return out


def quaternion(R):
    """(x, y, z, w) of a rotation matrix (Shepperd's method, stable for every rotation)."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)
