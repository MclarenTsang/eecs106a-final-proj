"""The field map: its geometry, how scans are placed in time, what the picture shows, and that the
LiDAR layer it builds from a simulator run lies on the true edges of the arena and the boxes."""
import copy
import json
import math
import os
import re

import cv2
import numpy as np
import pytest

import draw_field_map
import run_sim
from eye_bringup import field_map
from eye_bringup.field_map import FieldMap, bgr
from eye_planning.costmap import LidarMap
from recording import Recording

BRINGUP = os.path.join(os.path.dirname(__file__), '..', 'src', 'eye_bringup')
RES = 0.025


def wall_scan(wall_x=2.5, origin_x=1.0):
    """360 one-degree beams from the laser: the far wall at x = wall_x is all they hit."""
    angles = np.radians(np.arange(360))
    ranges = np.full(360, np.inf)
    ahead = np.cos(angles) > 0.5
    ranges[ahead] = (wall_x - origin_x) / np.cos(angles[ahead])
    return ranges, 0.0, math.tau / 360, 0.12, 3.5


def look_back(count=5):
    """A few beams straight back that hit nothing: they never touch the wall ahead."""
    return np.full(count, np.inf), math.pi - 0.02, 0.01, 0.12, 3.5


def one_beam(distance):
    """A single beam straight ahead of the laser."""
    return np.array([distance]), 0.0, 0.01, 0.12, 3.5


def see_twice(fm, pose, scan):
    """Map the same scan from a robot standing still at `pose`, twice: one scan is not enough to mark a
    cell occupied (a LiDAR hit counts 0.6, the threshold is 0.85), two are."""
    fm.on_state(0.0, pose)
    fm.on_state(0.1, pose)
    fm.on_scan(0.0, *scan)
    fm.on_scan(0.1, *scan)


def cell_of(fm, x, y):
    return int((y - fm.y0) // RES), int((x - fm.x0) // RES)


def occupied_near(fm, x, y):
    iy, ix = cell_of(fm, x, y)
    return bool(fm.lidar.occupied()[iy - 1:iy + 2, ix - 1:ix + 2].any())


def pixel(image, fm, x, y):
    px, py = fm.to_pixel(x, y)
    return image[py, px]


def is_near(color, expected, tolerance=6):
    return all(abs(int(a) - int(b)) <= tolerance for a, b in zip(color, expected))


# geometry -----------------------------------------------------------------------------------

def test_colours_are_given_as_rgb_and_used_as_bgr():
    assert bgr('#f47230') == (0x30, 0x72, 0xf4)


def test_to_pixel_puts_world_x_right_and_y_up():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    assert (fm.width, fm.height) == (880, 770)
    assert fm.to_pixel(-1.0, 2.5) == (0, 0)                  # top left of the picture
    assert fm.to_pixel(0.0, 0.0) == (220, 550)               # arena's origin corner, lower left
    assert fm.to_pixel(2.0, 1.5) == (660, 220)               # opposite corner, upper right
    assert fm.to_pixel(0.0, 1.5)[1] < fm.to_pixel(0.0, 0.0)[1]


def test_margin_is_a_whole_number_of_cells_lined_up_with_the_arena():
    fm = FieldMap(arena=(2.0, 1.5), resolution=RES, margin=1.01)
    assert fm.pad == 40
    assert fm.lidar.shape == (60 + 80, 80 + 80)
    assert np.allclose(fm.lidar.origin, (-1.0, -1.0))
    assert np.allclose(fm.lidar.origin, (fm.x0, fm.y0))


# the LiDAR layer ----------------------------------------------------------------------------

def test_lidar_layer_marks_a_wall_outside_the_arena():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0)
    see_twice(fm, (1.0, 0.75, 0.0), wall_scan(2.5, 1.0))
    occupied = fm.lidar.occupied()
    ys, xs = np.nonzero(occupied)
    assert len(xs) > 20
    wall = fm.x0 + (xs + 0.5) * RES
    assert np.all(np.abs(wall - 2.5) < 0.05)                 # all on the wall, 0.5 m outside
    assert np.all(wall > 2.0)
    assert occupied_near(fm, 2.5, 0.75)                      # straight ahead of the laser


def test_walls_seen_twice_stay_with_decay_one_but_fade_with_the_default():
    shape = (80, 160)
    keep = LidarMap(shape, RES, origin=(-1.0, -1.0), decay=1.0)
    fade = LidarMap(shape, RES, origin=(-1.0, -1.0))
    assert fade.decay < 1.0
    ranges = wall_scan(1.5, 0.0)[0]
    hit_cell = (int((0.0 + 1.0) / RES), int((1.5 + 1.0) / RES))
    for lidar in (keep, fade):
        lidar.update((0.0, 0.0, 0.0), ranges, math.tau / 360, 0.12, 3.5)
        assert not lidar.occupied()[hit_cell]                # one scan is not enough
        lidar.update((0.0, 0.0, 0.0), ranges, math.tau / 360, 0.12, 3.5)
        assert lidar.occupied()[hit_cell]
    behind = look_back()
    for _ in range(300):
        for lidar in (keep, fade):
            lidar.update((0.0, 0.0, 0.0), behind[0], behind[2], behind[3], behind[4], behind[1])
    assert keep.occupied()[hit_cell]
    assert not fade.occupied()[hit_cell]


def test_a_scan_is_mapped_at_the_pose_interpolated_to_its_stamp():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0)
    fm.on_state(1.0, (0.5, 0.75, 0.0))
    # One beam hits something at x = 1.9 (0.9 m ahead of the robot at t = 1.5, 1.0 m ahead of it at
    # t = 1.4); two scans are needed to mark the cell.
    ahead = (np.array([np.inf, 0.9, np.inf]), -0.01, 0.01, 0.12, 3.5)
    earlier = (np.array([np.inf, 1.0, np.inf]), -0.01, 0.01, 0.12, 3.5)
    fm.on_scan(1.4, *earlier)
    fm.on_scan(1.5, *ahead)
    assert not fm.lidar.occupied().any()                     # waiting for a pose after 1.5 s
    fm.on_state(2.0, (1.5, 0.75, 0.0))
    ys, xs = np.nonzero(fm.lidar.occupied())
    assert len(xs) == 1
    # At t = 1.5, halfway between the two poses, the robot was at x = 1.0, and at t = 1.4 at x = 0.9:
    # both scans put the hit at x = 1.9.
    assert abs(fm.x0 + (xs[0] + 0.5) * RES - 1.9) < RES
    assert abs(fm.y0 + (ys[0] + 0.5) * RES - 0.75) < RES


def test_a_scan_older_than_any_pose_is_not_mapped_at_a_wrong_one():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0)
    fm.on_scan(0.5, *wall_scan())
    fm.on_state(1.0, (1.0, 0.75, 0.0))
    fm.on_state(1.1, (1.0, 0.75, 0.0))
    assert not np.any(fm.lidar.logodds)
    assert not fm.pending


def test_scans_waiting_for_a_pose_are_bounded():
    fm = FieldMap()
    for i in range(100):
        fm.on_scan(10.0 + i, *look_back())
    assert len(fm.pending) <= field_map.PENDING_MAX


def test_the_laser_offset_moves_the_map():
    fm = FieldMap(arena=(2.0, 1.5), laser=(0.2, 0.0, 0.0))
    see_twice(fm, (0.8, 0.75, 0.0), wall_scan(2.5, 1.0))     # laser at x = 1.0
    assert occupied_near(fm, 2.5, 0.75)


def test_the_laser_offset_and_yaw_have_the_right_signs():
    # Base at (1.0, 0.75) facing +x. A laser 0.2 m to its left (+y) looking straight ahead hits at
    # y = 0.95; not at 0.55.
    fm = FieldMap(arena=(2.0, 1.5), laser=(0.0, 0.2, 0.0))
    see_twice(fm, (1.0, 0.75, 0.0), one_beam(1.0))
    assert occupied_near(fm, 2.0, 0.95) and not occupied_near(fm, 2.0, 0.55)
    # A laser turned 90 degrees to the left (+yaw) looks along +y: the hit is above the robot.
    fm = FieldMap(arena=(2.0, 1.5), laser=(0.0, 0.0, math.pi / 2))
    see_twice(fm, (1.0, 0.5, 0.0), one_beam(1.2))
    assert occupied_near(fm, 1.0, 1.7) and not occupied_near(fm, 1.0, -0.7)
    # Both with the base turned to face +y: left of the base is -x, so the laser is at x = 0.8
    # and a laser yawed a further +90 degrees looks along -x.
    fm = FieldMap(arena=(2.0, 1.5), laser=(0.0, 0.2, math.pi / 2))
    see_twice(fm, (1.0, 0.75, math.pi / 2), one_beam(0.5))
    assert occupied_near(fm, 0.3, 0.75) and not occupied_near(fm, 1.7, 0.75)


# bad values ----------------------------------------------------------------------------------

BAD = (math.nan, math.inf, -math.inf)


def test_a_non_finite_value_in_any_pose_or_position_is_ignored():
    fm = FieldMap(arena=(2.0, 1.5))
    for bad in BAD:
        fm.on_state(0.0, (bad, 0.5, 0.0))
        fm.on_state(0.0, (0.5, 0.5, bad))
        fm.on_state(bad, (0.5, 0.5, 0.0))
        fm.on_odom((0.5, bad, 0.0))
        fm.on_fix(0.0, (bad, 0.5, 0.0))
        fm.on_fix(bad, (0.5, 0.5, 0.0))
        fm.on_camera(0.0, bad, 0.5, 0.0)
        fm.on_camera(0.0, 0.5, 0.5, bad)
        fm.on_camera(bad, 0.5, 0.5, 0.0)
        fm.on_plan([(0.1, 0.1), (bad, 0.2)])
        fm.on_truth((0.5, bad, 0.0))
        fm.on_goal((bad, 1.0))
        fm.on_scan(bad, *one_beam(1.0))
        assert fm.on_grid(np.zeros((60, 80), np.int8), RES, (bad, 0.0)) is False
    assert fm.pose is None and fm._odom is None and not fm.history.stamps
    assert not fm.fixes and fm.fix_now is None and fm.camera is None and fm.plan is None
    assert not fm.truth_trail and fm.goal is None and not fm.pending and fm.memory is None
    fm.on_goal((1.0, 1.0))
    fm.on_goal((math.nan, 1.0))
    assert fm.goal == (1.0, 1.0)                              # ignored, not cleared
    fm.on_goal(None)
    assert fm.goal is None
    fm.render(1.0)                                            # and the picture still draws


def test_an_absurdly_far_camera_is_ignored_and_a_far_one_still_draws():
    fm = FieldMap(arena=(2.0, 1.5))
    fm.on_camera(0.0, 1e12, 0.0, 0.0)
    assert fm.camera is None
    fm.on_camera(0.0, 3000.0, -2000.0, 1.0)
    assert fm.render(0.5).shape[0] > 0


# trails -------------------------------------------------------------------------------------

def test_odometry_trail_starts_at_the_ekf_pose_and_drifts_away_from_it():
    fm = FieldMap()
    # Odometry runs in a frame turned by 90 degrees, and reads 10 % too far.
    fm.on_odom((0.0, 0.0, math.pi / 2))
    fm.on_state(0.0, (0.5, 0.5, 0.0))
    assert np.allclose(fm.odom_trail[0], (0.5, 0.5))
    for i in range(1, 31):
        fm.on_odom((0.0, 0.055 * i, math.pi / 2))
        fm.on_state(0.1 * i, (0.5 + 0.05 * i, 0.5, 0.0))
    ekf, odom = np.array(fm.ekf_trail), np.array(fm.odom_trail)
    assert np.allclose(ekf[-1], (2.0, 0.5))
    assert np.allclose(ekf[:, 1], 0.5)                       # the EKF trail is the state
    assert np.allclose(odom[-1], (0.5 + 0.055 * 30, 0.5))    # odometry, put in the world
    assert odom[-1, 0] - ekf[-1, 0] > 0.1
    assert np.allclose(odom[:, 1], 0.5)


def test_the_odometry_trail_waits_for_a_state_and_the_transform_is_fixed_once():
    fm = FieldMap()
    fm.on_odom((1.0, 1.0, 0.0))
    fm.on_odom((1.1, 1.0, 0.0))
    assert not fm.odom_trail                                 # no world frame yet
    fm.on_state(0.0, (3.0, 2.0, 0.0))
    fm.on_odom((1.5, 1.0, 0.0))
    fm.on_state(0.1, (9.0, 9.0, 1.0))                        # a far state does not re-anchor it
    assert np.allclose(fm.odom_trail[-1], (3.4, 2.0))


def test_trails_are_capped_and_only_grow_when_the_robot_moves():
    fm = FieldMap()
    for i in range(10):
        fm.on_state(0.1 * i, (0.5, 0.5, 0.0))
    assert len(fm.ekf_trail) == 1
    for i in range(field_map.TRAIL_MAX + 50):
        fm.on_state(10.0 + i * 0.1, (0.5 + 0.02 * (i % 2) + 0.04 * i, 0.5, 0.0))
    assert len(fm.ekf_trail) == field_map.TRAIL_MAX


# the picture --------------------------------------------------------------------------------

def test_an_empty_map_renders():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    image = fm.render(0.0)
    assert image.dtype == np.uint8
    assert image.shape == (max(770, field_map.MIN_HEIGHT), 880 + field_map.PANEL_WIDTH, 3)
    assert is_near(pixel(image, fm, -0.62, 0.62), bgr('#e7e7e7'), 1)        # never seen
    assert np.all(image[5, fm.width + 5] == bgr('#f9f9f9'))                  # the panel's paper
    assert (image[:, fm.width:] != bgr('#f9f9f9')).any()                      # and its legend


def test_the_legend_lists_ground_truth_only_when_there_is_some():
    fm = FieldMap()
    assert 'ground truth' not in [label for label, _ in fm._legend()]
    fm.on_truth((0.5, 0.5, 0.0))
    assert 'ground truth' in [label for label, _ in fm._legend()]


def fed_map():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    see_twice(fm, (1.0, 0.75, 0.0), wall_scan(2.5, 1.0))
    grid = np.zeros((60, 80), dtype=np.int8)
    grid[10, 20] = 100
    grid[40:45, 60:65] = -1
    fm.on_grid(grid, RES, (0.0, 0.0))
    return fm


def test_layers_have_their_colours_in_the_right_places():
    fm = fed_map()
    fm.on_fix(0.0, (0.3, 1.2, 0.0))
    fm.on_camera(0.0, 1.0, -0.6, math.pi / 2)
    fm.on_plan([(0.2, 1.3), (1.8, 1.3)])
    fm.on_scan(0.2, *look_back())                      # nothing in view now: no violet dots
    fm.on_state(0.2, (1.0, 0.75, 0.0))
    image = fm.render(1.0)

    blocked = pixel(image, fm, 20.5 * RES, 10.5 * RES)               # what Reachy sees blocked
    assert blocked[2] > 200 and blocked[0] < 140 and blocked[2] - blocked[0] > 80
    free = pixel(image, fm, 0.2, 0.2)                                 # seen free by Reachy
    assert is_near(free, tuple(int(0.88 * 255 + 0.12 * c) for c in bgr('#00b894')), 3)
    # -1 in Reachy's grid: no tint, just the LiDAR's free white under the view wedge's 10 %.
    unseen_by_reachy = pixel(image, fm, 62.5 * RES, 42.5 * RES)
    assert is_near(unseen_by_reachy, tuple(int(0.9 * 255 + 0.1 * c) for c in bgr('#00b894')), 3)
    ys, xs = np.nonzero(fm.lidar.occupied())
    wall = (fm.x0 + (xs[len(xs) // 2] + 0.5) * RES, fm.y0 + (ys[len(ys) // 2] + 0.5) * RES)
    assert wall[0] > 2.0                                              # outside the arena
    assert max(pixel(image, fm, *wall)) < 80                          # a LiDAR wall: dark
    assert is_near(pixel(image, fm, 1.0, 1.3), bgr('#ee7fac'), 4)     # the plan
    assert is_near(pixel(image, fm, 0.3, 1.2), bgr('#f2a600'), 4)     # a camera fix
    assert is_near(pixel(image, fm, 0.95, 0.75), bgr('#257de0'), 4)   # the robot
    px, py = fm.to_pixel(1.0, 0.75)
    ring = image[py - 26:py - 22, px]                                 # 23 px is the robot's edge
    assert (ring.min(axis=1) >= 250).any()                            # and just outside it: white
    assert is_near(pixel(image, fm, 1.0, -0.6), bgr('#00b894'), 4)    # Reachy
    assert image.shape[1] > fm.width                                  # the legend is to the right


def test_the_view_wedge_is_filled_when_the_camera_is_fresh_and_only_outlined_when_stale():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    fm.on_camera(10.0, 1.0, -0.6, math.pi / 2)
    inside = (1.2, 0.4)
    fresh = pixel(fm.render(11.0), fm, *inside)
    assert is_near(fresh, tuple(int(0.9 * 231 + 0.1 * c) for c in bgr('#00b894')), 3)
    stale_image = fm.render(13.0)
    assert is_near(pixel(stale_image, fm, *inside), bgr('#e7e7e7'), 1)       # no fill
    # The edge ray (37.5 degrees to the left of straight ahead) is still drawn, in grey.
    edge = (1.0 - 1.5 * math.sin(math.radians(37.5)), -0.6 + 1.5 * math.cos(math.radians(37.5)))
    grey = bgr('#666666')
    px, py = fm.to_pixel(*edge)
    window = stale_image[py - 2:py + 3, px - 2:px + 3].reshape(-1, 3)
    assert any(is_near(c, grey, 40) for c in window)


def test_the_camera_picture_is_shown_only_while_it_is_fresh():
    fm = FieldMap()
    fm.on_image(5.0, np.full((72, 128, 3), (10, 200, 10), dtype=np.uint8))
    shown = fm.render(6.0)[:, fm.width:]
    assert (np.all(shown == (10, 200, 10), axis=-1)).sum() > 1000
    gone = fm.render(8.5)[:, fm.width:]
    assert not (np.all(gone == (10, 200, 10), axis=-1)).any()


def test_status_text_and_camera_fix_age_change_the_picture():
    fm = FieldMap()
    a = fm.render(1.0)
    fm.on_fix(1.0, (0.5, 0.5, 0.0))
    b = fm.render(1.3)
    assert (a[:, fm.width:] != b[:, fm.width:]).any()
    assert fm._fix_text(1.3) == 'camera fix: 0.3 s ago'
    assert FieldMap()._fix_text(1.0) == 'camera fix: none yet'
    assert FieldMap()._pose_text() == 'EKF pose: none yet'


def test_camera_fix_dots_do_not_pile_up_while_the_robot_stands_still():
    fm = FieldMap()
    for i in range(5):                                        # no EKF pose yet: all kept
        fm.on_fix(float(i), (0.2 + 0.1 * i, 0.5, 0.0))
    assert len(fm.fixes) == 5
    fm = FieldMap()
    fm.on_state(0.0, (1.0, 0.75, 0.0))
    for i in range(1000):                                     # standing still
        fm.on_fix(float(i), (1.0, 0.75, 0.0))
    assert len(fm.fixes) == 1
    assert fm.fix_now == 999.0 and fm._fix_text(1000.5) == 'camera fix: 1.5 s ago'
    fm.on_state(1.0, (1.005, 0.75, 0.0))                      # 5 mm: still not enough
    fm.on_fix(1000.0, (1.005, 0.75, 0.0))
    assert len(fm.fixes) == 1
    fm.on_state(2.0, (1.02, 0.75, 0.0))                       # 2 cm since the kept one
    fm.on_fix(1001.0, (1.02, 0.75, 0.0))
    assert len(fm.fixes) == 2
    fm.on_fix(1002.0, (1.02, 0.75, 0.0))
    assert len(fm.fixes) == 2 and fm.fix_now == 1002.0
    for i in range(field_map.FIXES_MAX + 100):                # still bounded
        fm.on_state(3.0 + i, (1.0 + 0.02 * (i + 2), 0.75, 0.0))
        fm.on_fix(3.0 + i, (1.0, 0.75, 0.0))
    assert len(fm.fixes) == field_map.FIXES_MAX


# the objects --------------------------------------------------------------------------------

CRIMSON = bgr('#990038')


def objects_map():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    fm.on_objects(10.0, [{'label': 'bottle', 'confidence': 0.82, 'x': 1.2, 'y': 0.45}])
    return fm


def test_parse_objects_reads_a_list_and_a_dict_with_objects():
    item = {'label': 'bottle', 'confidence': 0.82, 'x': 1.2, 'y': 0.8, 'width': 0.1, 'depth': 0.2,
            'height': 0.3}
    for text in (json.dumps([item]), json.dumps({'stamp': 1.0, 'objects': [item]})):
        (obj,) = field_map.parse_objects(text)
        assert obj == dict(item, radius=None)
    (bare,) = field_map.parse_objects('[{"label": "cup", "x": 1, "y": 2}]')
    assert bare['confidence'] is bare['width'] is bare['radius'] is None


def test_parse_objects_reads_the_alternative_key_names():
    for key in ('xyz', 'position', 'contact_xyz'):
        (obj,) = field_map.parse_objects(json.dumps(
            [{'class': 'can', key: [0.5, 0.25, 0.1], 'width_m': 0.1, 'depth_m': 0.2, 'height_m': 0.3}]))
        assert (obj['label'], obj['x'], obj['y']) == ('can', 0.5, 0.25)
        assert (obj['width'], obj['depth'], obj['height']) == (0.1, 0.2, 0.3)
    (obj,) = field_map.parse_objects('[{"name": "mug", "x": 1, "y": 2}]')
    assert obj['label'] == 'mug'


def test_parse_objects_reads_the_detectors_real_message_with_its_radius():
    text = json.dumps({'stamp': 1796862712.345, 'frame': 'world', 'objects': [
        {'label': 'bottle', 'confidence': 0.82, 'x': 1.2, 'y': 0.8, 'z': 0.1, 'radius': 0.06}]})
    (obj,) = field_map.parse_objects(text)
    assert obj == {'label': 'bottle', 'confidence': 0.82, 'x': 1.2, 'y': 0.8, 'width': 0.12,
                   'depth': 0.12, 'height': None, 'radius': 0.06}
    (own,) = field_map.parse_objects('[{"x": 0, "y": 0, "radius": 0.5, "width": 0.3}]')
    assert (own['width'], own['depth']) == (0.3, 1.0)        # a given size wins over the radius
    assert field_map.parse_objects('{"stamp": 1.0, "frame": "world", "objects": []}') == []
    fm = FieldMap()
    assert fm.on_objects(1.0, field_map.parse_objects(text)) == 1
    assert fm.state(1.0)['objects'][0]['radius'] == 0.06


def test_parse_objects_drops_items_without_a_position_and_names_the_unnamed():
    text = json.dumps([{'label': 'a'}, {'label': 'b', 'x': 1.0}, {'label': 'c', 'xyz': [1.0]},
                       {'label': 'd', 'x': math.nan, 'y': 1.0}, {'label': 'e', 'x': 'far', 'y': 1},
                       'text', None, {'x': 1.0, 'y': 2.0}, {'label': '  ', 'x': 3.0, 'y': 4.0}])
    assert [(o['label'], o['x']) for o in field_map.parse_objects(text)] == [('object', 1.0),
                                                                              ('object', 3.0)]
    assert field_map.parse_objects('[{"label": "n", "x": NaN, "y": 1}]') == []


@pytest.mark.parametrize('text', ['', 'not json', '{"objects": 5}', '5', 'null', '{"a": []}',
                                  None, 7, b'[]', ['x']])
def test_parse_objects_never_raises_on_bad_input(text):
    assert field_map.parse_objects(text) == []


def test_matches_is_a_case_insensitive_substring_and_a_blank_query_matches_nothing():
    assert field_map.matches('Water Bottle', 'bottle') and field_map.matches('bottle', ' BOT ')
    assert not field_map.matches('bottle', 'cup')
    for blank in ('', '   ', None):
        assert not field_map.matches('bottle', blank)


def test_on_objects_keeps_the_valid_records_and_replaces_the_previous_set():
    fm = FieldMap()
    assert fm.on_objects(1.0, [{'label': 'a', 'x': 0.5, 'y': 0.5}, {'label': 'b', 'x': 1.0, 'y': 1.0},
                               {'label': 'x' * 100, 'x': 1.5, 'y': 1.0}]) == 3
    assert len(fm.objects[2]['label']) == field_map.LABEL_MAX
    for bad in BAD + (1e7, -1e7):
        assert fm.on_objects(1.0, [{'label': 'c', 'x': bad, 'y': 0.5},
                                   {'label': 'c', 'x': 0.5, 'y': bad}]) == 0
    assert fm.objects == []
    assert fm.on_objects(2.0, [{'label': 'c', 'x': 0.5, 'y': 0.5, 'width': math.inf, 'depth': 1e9}]) == 1
    assert fm.objects[0]['width'] is None and fm.objects[0]['depth'] is None
    assert fm.on_objects(math.nan, [{'label': 'c', 'x': 0.5, 'y': 0.5}]) == 0
    assert fm.on_objects(3.0, [{'label': 'd', 'x': 0.5, 'y': 0.5}]) == 1
    assert [o['label'] for o in fm.objects] == ['d']


def test_an_object_is_drawn_at_its_world_position_and_not_without_one():
    fm = objects_map()
    assert is_near(pixel(fm.render(10.5), fm, 1.2, 0.45), CRIMSON, 4)
    assert not is_near(pixel(FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220).render(10.5), fm,
                             1.2, 0.45), CRIMSON, 20)
    assert 'Detected object (YOLO)' in [label for label, _ in fm._legend()]


def test_objects_disappear_once_older_than_objects_stale():
    fm = objects_map()
    assert is_near(pixel(fm.render(10.0 + field_map.OBJECTS_STALE), fm, 1.2, 0.45), CRIMSON, 4)
    stale = fm.render(10.1 + field_map.OBJECTS_STALE)
    assert is_near(pixel(stale, fm, 1.2, 0.45), bgr('#e7e7e7'), 1)
    assert np.array_equal(stale, FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220).render(
        10.1 + field_map.OBJECTS_STALE))


def test_a_selected_object_is_ringed_and_a_search_that_matches_nothing_changes_nothing():
    fm = objects_map()
    plain = fm.render(10.5)
    fm.select('no such thing')
    assert np.array_equal(fm.render(10.5), plain)
    fm.select('BOT')
    ringed = fm.render(10.5)
    px, py = fm.to_pixel(1.2, 0.45)
    around = (slice(py - 20, py + 21), slice(px - 20, px + 21))
    assert (ringed[around] != plain[around]).any()
    assert is_near(ringed[py, px], CRIMSON, 4)                          # still the same marker
    assert is_near(ringed[py, px + 15], bgr('#191919'), 40)             # the ink ring
    fm.select(None)
    assert np.array_equal(fm.render(10.5), plain)


def test_the_footprint_of_an_object_with_a_size_is_outlined():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    fm.on_objects(1.0, [{'label': 'box', 'x': 1.0, 'y': 0.75, 'width': 0.4, 'depth': 0.2}])
    image = fm.render(1.0)
    assert is_near(pixel(image, fm, 1.2, 0.75), CRIMSON, 40)             # right edge, width along x
    assert is_near(pixel(image, fm, 1.0, 0.85), CRIMSON, 40)             # top edge, depth along y
    assert not is_near(pixel(image, fm, 1.0, 0.95), CRIMSON, 40)


def test_an_object_outside_the_picture_is_clamped_inside_it_and_does_not_raise():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    fm.on_objects(1.0, [{'label': 'far', 'x': 50.0, 'y': -40.0, 'width': 3.0, 'depth': 1e5},
                        {'label': 'left', 'x': -9.0, 'y': 0.75}])
    fm.select('far')
    image = fm.render(1.0)
    assert image.shape[1] == fm.width + field_map.PANEL_WIDTH
    corner = image[fm.height - 20:fm.height, fm.width - 20:fm.width].reshape(-1, 3)
    assert any(is_near(c, CRIMSON, 4) for c in corner)                  # bottom right
    assert any(is_near(c, CRIMSON, 4) for c in image[fm.to_pixel(0, 0.75)[1], :20])   # left edge


def test_the_status_panel_counts_the_objects_and_lists_six(monkeypatch):
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    empty = fm.render(1.0)[:, fm.width:]
    fm.on_objects(1.0, [{'label': f'o{i}', 'x': 0.1 * i, 'y': 0.5} for i in range(9)])
    lines = []
    real = cv2.putText
    monkeypatch.setattr(field_map.cv2, 'putText',
                        lambda img, text, *a, **kw: (lines.append(text), real(img, text, *a, **kw))[1])
    image = fm.render(1.0)
    assert 'Objects: 9' in lines
    assert [t for t in lines if t.startswith('o') and '  (' in t] == [
        f'o{i}  ({0.1 * i:.2f}, 0.50)' for i in range(6)]
    assert (image[:, fm.width:] != empty).any()


def test_without_the_thumbnail_the_camera_image_is_left_off_but_still_served_as_jpeg():
    fm = FieldMap()
    plain = fm.render(6.0)
    fm.on_image(5.0, np.full((72, 128, 3), (10, 200, 10), dtype=np.uint8))
    assert np.array_equal(fm.render(6.0, thumbnail=False), plain)
    assert not np.array_equal(fm.render(6.0), plain)
    jpeg = fm.camera_jpeg(6.0)
    assert jpeg[:2] == b'\xff\xd8'
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (72, 128, 3)
    assert fm.camera_jpeg(5.0 + field_map.STALE + 0.1) is None
    assert FieldMap().camera_jpeg(1.0) is None


def test_the_encoders_round_trip():
    image = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert np.array_equal(cv2.imdecode(np.frombuffer(field_map.encode_png(image), np.uint8),
                                       cv2.IMREAD_COLOR), image)
    jpeg = field_map.encode_jpeg(image, quality=95)
    assert jpeg[:2] == b'\xff\xd8'
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == image.shape


def test_state_is_json_and_its_map_formula_agrees_with_to_pixel():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    fm.on_state(0.0, (1.0, 0.75, 0.5))
    fm.on_camera(5.0, 0.5, -0.5, None)
    fm.on_goal((1.5, 1.0))
    fm.on_plan([(0.0, 0.0), (1.0, 1.0), (1.5, 1.0)])
    fm.on_image(5.0, np.zeros((72, 128, 3), np.uint8))
    fm.on_objects(5.0, [{'label': 'bottle', 'confidence': 0.8, 'x': 1.2, 'y': 0.45, 'radius': 0.05},
                        {'label': 'cup', 'x': 0.4, 'y': 1.0}])
    fm.select('bott')
    state = json.loads(json.dumps(fm.state(5.5)))
    assert set(state) == {'time', 'arena', 'image', 'map', 'robot', 'camera', 'camera_image', 'goal',
                          'plan_points', 'remaining_m', 'objects', 'objects_age', 'selected'}
    assert state['arena'] == [2.0, 1.5] and state['plan_points'] == 3 and state['goal'] == [1.5, 1.0]
    assert state['image'] == {'width': fm.render(5.5).shape[1], 'height': fm.render(5.5).shape[0]}
    assert state['robot'] == {'x': 1.0, 'y': 0.75, 'yaw': 0.5}
    assert state['camera'] == {'x': 0.5, 'y': -0.5, 'yaw': None, 'age': 0.5}
    assert state['camera_image'] == {'width': 128, 'height': 72, 'age': 0.5}
    assert state['selected'] == 'bott' and state['objects_age'] == 0.5
    m = state['map']
    for x, y in [(0.0, 0.0), (1.234, 0.567), (2.0, 1.5), (-0.9, 2.3), (1.995, -0.77)]:
        assert (round(m['left'] + (x - m['x_min']) * m['scale']),
                round(m['top'] + (m['y_max'] - y) * m['scale'])) == fm.to_pixel(x, y)
    bottle, cup = state['objects']
    assert (bottle['selected'], cup['selected']) == (True, False)
    assert set(bottle) == {'label', 'confidence', 'x', 'y', 'width', 'depth', 'height', 'radius',
                           'selected'}
    assert bottle['radius'] == 0.05 and bottle['width'] == 0.1 and cup['width'] is None
    later = fm.state(5.0 + field_map.OBJECTS_STALE + 1.0)
    assert later['objects'] == [] and later['objects_age'] > field_map.OBJECTS_STALE
    assert later['camera_image'] is None                     # the image is stale too


def test_state_is_null_before_any_input():
    state = json.loads(json.dumps(FieldMap().state(1.0)))
    assert state['robot'] is state['camera'] is state['goal'] is state['camera_image'] is None
    assert state['objects'] == [] and state['objects_age'] is None and state['selected'] == ''
    assert state['plan_points'] == 0


# Reachy's grid ------------------------------------------------------------------------------

def is_orange(color):
    return color[2] > 200 and color[0] < 140 and color[2] - color[0] > 80


@pytest.mark.parametrize('resolution', [0.025, 0.1])
def test_a_grid_whose_resolution_went_through_float32_is_accepted(resolution):
    fm = FieldMap(arena=(2.0, 1.5), resolution=resolution)
    nx, ny = round(2.0 / resolution), round(1.5 / resolution)
    assert fm.on_grid(np.zeros((ny, nx), np.int8), float(np.float32(resolution)), (0.0, 0.0))
    assert fm.latest is not None
    assert float(np.float32(resolution)) != resolution          # it really was rounded


def test_a_grid_on_other_cells_is_rejected_and_leaves_the_layer_as_it_was():
    fm = FieldMap(arena=(2.0, 1.5))
    good = np.zeros((60, 80), np.int8)
    assert fm.on_grid(good, RES, (0.0, 0.0)) is True
    memory = fm.memory
    assert fm.on_grid(np.zeros((30, 40), np.int8), 0.05, (0.0, 0.0)) is False
    assert fm.on_grid(good, 0.0251, (0.0, 0.0)) is False      # 0.4 % off is not float32 rounding
    assert fm.on_grid(good, RES, (0.0123, 0.0)) is False      # between our cells
    assert fm.on_grid(good, RES, (10.0, 10.0)) is False       # nowhere near the arena
    assert fm.on_grid(np.zeros(5, np.int8), RES, (0.0, 0.0)) is False
    assert fm.memory is memory and fm.latest.shape == (60, 80)


def test_a_grid_with_a_non_zero_origin_is_drawn_at_the_right_cells():
    fm = FieldMap(arena=(2.0, 1.5), margin=1.0, scale=220)
    grid = np.zeros((20, 20), np.int8)
    grid[3, 5] = 100                                          # row 3, column 5 of the grid
    assert fm.on_grid(grid, float(np.float32(RES)), (0.5, 0.25))
    image = fm.render(1.0)
    assert is_orange(pixel(image, fm, 0.5 + 5.5 * RES, 0.25 + 3.5 * RES))
    assert not is_orange(pixel(image, fm, 0.5 + 3.5 * RES, 0.25 + 5.5 * RES))      # x and y not swapped
    assert not is_orange(pixel(image, fm, 5.5 * RES, 3.5 * RES))                   # not at the origin
    # The grid covers 0.5 m x 0.5 m: seen free there (aqua 12 % on "never seen" grey), nothing
    # tinted outside it.
    aqua = bgr('#00b894')
    assert is_near(pixel(image, fm, 0.75, 0.5), tuple(int(0.88 * 231 + 0.12 * c) for c in aqua), 3)
    assert is_near(pixel(image, fm, 1.5, 1.2), bgr('#e7e7e7'), 1)


def test_write_replaces_the_file_atomically_and_reports_failure(tmp_path):
    image = np.zeros((10, 10, 3), np.uint8)
    path = str(tmp_path / 'map.png')
    assert field_map.write(image, path)
    assert cv2.imread(path).shape == (10, 10, 3)
    assert not os.path.exists(path + '.tmp.png')
    assert not field_map.write(image, str(tmp_path / 'missing' / 'map.png'))   # no exception


def test_the_viewer_page_is_self_contained_and_swaps_pictures_off_screen():
    html = field_map.VIEWER_HTML
    assert 'map.png?t=' in html and '500' in html and 'new Image()' in html
    assert 'onload' in html and not re.search(r'(src|href)="https?:', html)


# a simulator run ---------------------------------------------------------------------------

def test_the_command_line_writes_a_picture_and_a_video(tmp_path, capsys):
    out, video = tmp_path / 'm.png', tmp_path / 'm.mp4'
    assert draw_field_map.main(['--scenario', 'hidden_box', '--out', str(out),
                                '--video', str(video)]) == 0
    image = cv2.imread(str(out))
    assert image is not None and image.shape[0] >= 770 and image.shape[1] > 1000
    capture = cv2.VideoCapture(str(video))
    frames = 0
    while capture.read()[0]:
        frames += 1
    assert frames > 50
    assert 'LiDAR cells occupied' in capsys.readouterr().out


def test_the_command_line_needs_exactly_one_source(tmp_path):
    with pytest.raises(SystemExit):
        draw_field_map.main(['--out', str(tmp_path / 'm.png')])
    with pytest.raises(SystemExit):
        draw_field_map.main(['run.npz', '--scenario', 'floor', '--out', str(tmp_path / 'm.png')])


@pytest.fixture(scope='module')
def hidden_box():
    return run_sim.run('hidden_box', seed=0, record=True)


def distance_to_edges(points, boxes, arena, walls=True):
    """Distance from each point to the nearest edge a simulated LiDAR beam can hit."""
    segments = []
    for box in boxes:
        x0, y0, x1, y1 = (box['cx'] - box['w'] / 2, box['cy'] - box['h'] / 2,
                          box['cx'] + box['w'] / 2, box['cy'] + box['h'] / 2)
        segments += [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]
    if walls:
        w, h = arena
        segments += [(0, 0, w, 0), (w, 0, w, h), (w, h, 0, h), (0, h, 0, 0)]
    best = np.full(len(points), np.inf)
    for x0, y0, x1, y1 in segments:
        d = np.array([x1 - x0, y1 - y0])
        t = np.clip(((points - (x0, y0)) @ d) / (d @ d), 0.0, 1.0)
        nearest = np.array([x0, y0]) + t[:, None] * d
        best = np.minimum(best, np.hypot(*(points - nearest).T))
    return best


def test_lidar_cells_of_a_simulated_run_lie_on_the_true_edges(hidden_box, tmp_path):
    rec = hidden_box['recording']
    image, info = draw_field_map.draw(rec, str(tmp_path / 'm.png'))
    fm = info['fm']
    ys, xs = np.nonzero(fm.lidar.occupied())
    assert len(xs) > 50
    centres = np.stack([fm.x0 + (xs + 0.5) * RES, fm.y0 + (ys + 0.5) * RES], axis=1)
    world = hidden_box['sim'].world
    boxes = [dict(cx=b.cx, cy=b.cy, w=b.w, h=b.h) for b in world.boxes.values()]
    error = distance_to_edges(centres, boxes, (world.width, world.height), world.walls)
    share = float(np.mean(error <= 0.075))
    print(f'{len(xs)} occupied cells, {100 * share:.1f} % within 7.5 cm of a true edge, '
          f'median {100 * np.median(error):.1f} cm, 95th percentile '
          f'{100 * np.percentile(error, 95):.1f} cm')
    assert share >= 0.80


def test_the_run_is_drawn_from_a_saved_recording_with_the_camera_wedge(hidden_box, tmp_path):
    hidden_box['recording'].save(tmp_path / 'run.npz')
    out = tmp_path / 'm.png'
    assert draw_field_map.main([str(tmp_path / 'run.npz'), '--out', str(out)]) == 0
    image = cv2.imread(str(out))
    assert image.shape[0] >= 480
    # Reachy stands at (1.5, -0.6) in the scenario, inside the default 1.5 m margin: its aqua
    # marker is in the picture, at that spot.
    fm = field_map.FieldMap((3.0, 2.0))
    assert fm.pad * RES == pytest.approx(1.5) and fm.height < 1000 + 1
    assert is_near(pixel(image, fm, 1.5, -0.6), bgr('#00b894'), 6)


def test_reachy_outside_the_picture_is_drawn_clamped_to_its_edge_and_labelled(monkeypatch):
    texts = []
    real = cv2.putText
    monkeypatch.setattr(field_map.cv2, 'putText',
                        lambda img, text, *a, **kw: (texts.append(text), real(img, text, *a, **kw))[1])
    fm = FieldMap((3.0, 2.0), margin=0.5, scale=200)         # the picture ends at y = -0.5
    fm.on_camera(0.0, 1.5, -0.6, math.pi / 2)
    image = fm.render(1.0)
    px = fm.to_pixel(1.5, 0.0)[0]
    assert is_near(image[fm.height - 9, px], bgr('#00b894'), 6)      # on the bottom edge
    assert 'Reachy (off map)' in texts and 'Reachy' not in texts
    # The wedge edges still come from the true position: the rays go up from below the picture.
    edge = (1.5 - 1.0 * math.sin(math.radians(37.5)), -0.6 + 1.0 * math.cos(math.radians(37.5)))
    window = image[fm.to_pixel(*edge)[1] - 2:fm.to_pixel(*edge)[1] + 3,
                   fm.to_pixel(*edge)[0] - 2:fm.to_pixel(*edge)[0] + 3].reshape(-1, 3)
    assert any(is_near(c, bgr('#00b894'), 40) for c in window)
    # A camera past the left edge and the top is pinned to that corner instead.
    texts.clear()
    fm.on_camera(0.0, -3.0, 5.0, 0.0)
    image = fm.render(1.0)
    assert is_near(image[8, 8], bgr('#00b894'), 6) and 'Reachy (off map)' in texts
    # An in-picture camera keeps its plain label, wherever it is.
    texts.clear()
    fm.on_camera(0.0, 1.5, 0.5, 0.0)
    fm.render(1.0)
    assert 'Reachy' in texts and 'Reachy (off map)' not in texts


def test_the_default_picture_of_the_real_arena_is_under_a_thousand_pixels_tall():
    fm = FieldMap(arena=(2.0, 1.5))
    assert fm.height <= 1000 and fm.render(0.0).shape[0] <= 1000


def test_a_recording_with_no_camera_stream_still_draws_with_the_camera_from_meta(hidden_box,
                                                                                tmp_path):
    rec = copy.deepcopy(hidden_box['recording'])
    rec.data['camera'] = {key: [] for key in rec.data['camera']}    # as in a file made before it
    rec.save(tmp_path / 'old.npz')
    image, info = draw_field_map.draw(Recording.load(tmp_path / 'old.npz'), str(tmp_path / 'm.png'))
    fm = info['fm']
    assert fm.camera is not None
    assert fm.camera[1:3] == pytest.approx((1.5, -0.6))


# the launch files ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['sim', 'robot'])
def test_launch_files_declare_the_field_map_arguments_off_by_default(name):
    with open(os.path.join(BRINGUP, 'launch', name + '.launch.py')) as f:
        source = f.read()
    assert re.search(r"DeclareLaunchArgument\('field_map',\s*default_value='false'", source)
    assert re.search(r"DeclareLaunchArgument\('field_map_dir',\s*default_value='field_map'", source)
    assert re.search(r"DeclareLaunchArgument\('field_map_margin',\s*default_value='1.5'", source)
    assert re.search(r"'margin': ParameterValue\(LaunchConfiguration\('field_map_margin'\),\s*"
                     r"value_type=float\)", source)
    camera = re.search(r"DeclareLaunchArgument\('field_map_camera',\s*default_value='false'", source)
    assert bool(camera) == (name == 'robot')                 # only on the real robots
    assert "IfCondition(LaunchConfiguration('field_map'))" in source
    assert "executable='field_map_node'" in source


def test_the_node_is_installed_with_its_dependency():
    with open(os.path.join(BRINGUP, 'setup.py')) as f:
        assert 'field_map_node = eye_bringup.field_map_node:main' in f.read()
    with open(os.path.join(BRINGUP, 'package.xml')) as f:
        assert '<exec_depend>nav_msgs</exec_depend>' in f.read()


def test_remaining_follows_the_route_and_rejects_partial_plans():
    fm = FieldMap()
    fm.on_state(1., (0.5, 0., 0.))
    fm.on_goal((1., 1.))
    assert fm.remaining() is None
    fm.on_plan([(0., 0.), (1., 0.), (1., 0.), (1., 1.)])
    assert fm.state(1.)['remaining_m'] == pytest.approx(1.5)
    fm.on_goal((1., 2.))
    assert fm.remaining() is None
