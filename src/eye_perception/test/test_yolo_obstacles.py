"""Unit tests for YOLO 2D -> 3D floor-ray localization, TurtleBot distance, and grid mapping."""
import json
import math

import cv2
import numpy as np
import pytest

from eye_perception.synthetic import camera_matrix, look_at
from eye_perception.tag_localizer import camera_body, inv_T
from eye_perception.yolo_obstacles import (
    YoloDetection,
    camera_from_mount,
    draw_yolo_overlay,
    localize_detections,
    objects_json,
    project_pixel_to_floor,
    yolo_obstacle_grid,
)

IMAGE_SHAPE = (720, 1280, 3)


def _project_world_box(points_world, K, T_world_cam):
    """Project 3D points into image pixels and return `(x1, y1, x2, y2)`."""
    T_cam_world = inv_T(T_world_cam)
    rvec, _ = cv2.Rodrigues(T_cam_world[:3, :3])
    uv, _ = cv2.projectPoints(np.asarray(points_world, dtype=float),
                              rvec, T_cam_world[:3, 3], K, None)
    uv = uv.reshape(-1, 2)
    return (float(uv[:, 0].min()), float(uv[:, 1].min()),
            float(uv[:, 0].max()), float(uv[:, 1].max()))


def test_camera_from_mount_matches_body_convention():
    T_world_cam = camera_from_mount(height_m=0.80, pitch_deg=30.0, yaw_deg=0.0)
    body = camera_body(T_world_cam)
    assert np.allclose(body[:3, 3], [0.0, 0.0, 0.80])
    # Body x-axis tilts downward by 30 deg: [cos 30, 0, -sin 30].
    assert np.allclose(body[:3, 0], [math.cos(math.radians(30.0)), 0.0, -0.5], atol=1e-6)
    # Principal-point ray hits floor at x = h / tan(30 deg), y = 0.
    K = camera_matrix()
    hit = project_pixel_to_floor((K[0, 2], K[1, 2]), K, None, T_world_cam)
    assert hit is not None
    assert np.allclose(hit, [0.80 / math.tan(math.radians(30.0)), 0.0, 0.0], atol=1e-4)


def test_localize_box_recovers_exact_floor_xyz_height_and_robot_distance():
    K = camera_matrix()
    # Camera at (0, 0, 1.0) looking straight along +x, tilted down toward (1.8, 0.0, 0.0).
    T_world_cam = look_at([0.0, 0.0, 1.0], [1.8, 0.0, 0.0])

    # Front vertical face of a 0.24 m wide x 0.30 m tall obstacle standing at x = 1.60, y = 0.20.
    front_face = [
        [1.60, 0.08, 0.00],
        [1.60, 0.32, 0.00],
        [1.60, 0.32, 0.30],
        [1.60, 0.08, 0.30],
    ]
    box = _project_world_box(front_face, K, T_world_cam)
    robot_pose = (0.60, 0.20, 0.0)  # 1.00 m behind the front face, facing +x

    obs_list = localize_detections(
        [YoloDetection(box=box, confidence=0.92, class_id=39, label='bottle')],
        IMAGE_SHAPE, K, T_world_cam,
        robot_pose=robot_pose, robot_radius=0.105, center_shift=False,
    )
    assert len(obs_list) == 1
    obs = obs_list[0]
    assert obs.label == 'bottle'
    assert np.allclose(obs.contact_xyz, [1.60, 0.20, 0.0], atol=0.015)
    assert obs.width_m == pytest.approx(0.24, abs=0.035)
    assert obs.height_m == pytest.approx(0.30, abs=0.02)
    assert obs.xyz[2] == pytest.approx(0.15, abs=0.015)
    assert obs.reachy_distance_m == pytest.approx(math.hypot(1.60, 0.20), abs=0.02)
    assert obs.distance_m == pytest.approx(1.00, abs=0.015)
    assert obs.clearance_m == pytest.approx(1.00 - 0.105, abs=0.015)
    assert obs.bearing_rad == pytest.approx(0.0, abs=math.radians(1.5))
    assert obs.robot_rel_xy[0] == pytest.approx(1.00, abs=0.015)
    assert abs(obs.robot_rel_xy[1]) < 0.015
    assert obs.cam_xyz[2] > 1.0


def test_self_filter_and_tag_filter_suppress_robot_and_anchor_detections():
    K = camera_matrix()
    T_world_cam = look_at([0.0, 0.0, 1.0], [1.5, 0.0, 0.0])
    robot_box = _project_world_box(
        [[1.20, -0.10, 0.0], [1.20, 0.10, 0.0], [1.20, 0.10, 0.20], [1.20, -0.10, 0.20]],
        K, T_world_cam,
    )
    tag_corners = np.array([[500.0, 400.0], [560.0, 400.0], [560.0, 460.0], [500.0, 460.0]])
    tag_box = (495.0, 395.0, 565.0, 465.0)

    obs_list = localize_detections(
        [
            YoloDetection(box=robot_box, confidence=0.88, label='robot'),
            YoloDetection(box=tag_box, confidence=0.80, label='book'),
        ],
        IMAGE_SHAPE, K, T_world_cam,
        robot_pose=(1.20, 0.0, 0.0),
        ignore_tags=[tag_corners],
    )
    assert obs_list == []


def test_yolo_grid_and_overlay():
    K = camera_matrix()
    T_world_cam = camera_from_mount(0.90, 30.0)
    box = _project_world_box(
        [[1.20, -0.10, 0.0], [1.20, 0.10, 0.0], [1.20, 0.10, 0.20], [1.20, -0.10, 0.20]],
        K, T_world_cam,
    )
    obs = localize_detections([YoloDetection(box=box, confidence=0.9, label='cup')],
                              IMAGE_SHAPE, K, T_world_cam, robot_pose=(0.4, 0.0, 0.0))
    assert len(obs) == 1
    grid = yolo_obstacle_grid(obs, (2.5, 2.0), 0.025)
    ix = int(obs[0].xyz[0] / 0.025)
    iy = int(obs[0].xyz[1] / 0.025)
    assert grid[iy, ix] == 100

    blank = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    vis = draw_yolo_overlay(blank, obs, ['test header'])
    assert vis.shape == IMAGE_SHAPE
    assert vis.sum() > 0


def test_objects_json_has_labelled_world_positions_rounded_to_three_decimals():
    K = camera_matrix()
    T_world_cam = look_at([0.0, 0.0, 1.0], [1.8, 0.0, 0.0])
    box = _project_world_box([[1.5, -0.1, 0.0], [1.5, 0.1, 0.0], [1.5, 0.1, 0.2], [1.5, -0.1, 0.2]],
                             K, T_world_cam)
    found = localize_detections([YoloDetection(box=box, confidence=0.8234567, label='bottle')],
                                IMAGE_SHAPE, K, T_world_cam)
    data = json.loads(objects_json(12.3456789, found))
    assert data['stamp'] == 12.346
    assert data['frame'] == 'world'
    assert len(data['objects']) == 1
    obj = data['objects'][0]
    assert set(obj) == {'label', 'confidence', 'x', 'y', 'z', 'radius'}
    assert obj['label'] == 'bottle'
    assert obj['confidence'] == 0.823
    assert (obj['x'], obj['y'], obj['z']) == tuple(round(v, 3) for v in found[0].xyz)
    assert obj['radius'] == round(max(found[0].width_m, found[0].depth_m) / 2.0, 3)
    assert obj['radius'] > 0.0


def test_objects_json_is_valid_with_no_detections():
    assert json.loads(objects_json(1.0, [])) == {'stamp': 1.0, 'frame': 'world', 'objects': []}
