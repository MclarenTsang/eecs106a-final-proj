import math

import numpy as np
import pytest

from eye_estimation.head_tracker import (SWEEP_MAX, HeadTracker, lead_point, pan_command,
                                         search_pan, wrap)

CAMERA = (1.5, -0.6)
FACING = math.pi / 2                # Reachy's base faces world +y


def test_holds_still_inside_the_deadband():
    assert pan_command((1.6, 1.0), CAMERA, FACING, last_cmd=0.0) == 0.0


def test_turns_to_the_robot_outside_the_deadband():
    cmd = pan_command((0.3, 0.3), CAMERA, FACING, last_cmd=0.0)
    assert math.isclose(cmd, math.atan2(0.9, -1.2) - FACING)
    assert cmd > 0.0                # robot is to the left, pan is counter-clockwise


def test_never_commands_past_the_limit():
    limit = math.radians(155.0)
    assert pan_command((1.4, -2.0), CAMERA, FACING, last_cmd=0.0) == limit


# --- HeadTracker ------------------------------------------------------------------------------

VIEW = math.radians(75.0)
LIMIT = math.radians(155.0)


def in_view(pan, point, view=VIEW):
    """Is `point` inside the field of view when the head is at `pan`? (CAMERA, FACING)"""
    bearing = math.atan2(point[1] - CAMERA[1], point[0] - CAMERA[0])
    return abs(wrap(bearing - FACING - pan)) < view / 2


def test_leads_a_robot_that_moves_sideways():
    robot = (1.5, 0.9)                      # straight ahead of the camera, driving along +x
    tracker = HeadTracker(base_facing=FACING, deadband=math.radians(1.0))
    still = tracker.update(0.0, (*robot, 0.0), 0.0, CAMERA)
    assert still == 0.0
    cmd = tracker.update(0.1, (*robot, 0.0), 0.4, CAMERA)
    ahead = (robot[0] + 0.4 * 0.5, robot[1])                    # where it is in 0.5 s
    assert math.isclose(cmd, math.atan2(ahead[1] - CAMERA[1], ahead[0] - CAMERA[0]) - FACING)
    assert cmd < 0.0                        # +x is clockwise from where Reachy faces


def test_lead_point_follows_the_heading():
    assert lead_point((1.0, 2.0), math.pi / 2, 0.2) == pytest.approx((1.0, 2.1))
    assert lead_point((1.0, 2.0), 1.0, 0.0) == (1.0, 2.0)


def test_the_command_never_gets_within_10_degrees_of_the_limit():
    tracker = HeadTracker(base_facing=FACING, limit=LIMIT)
    edge = LIMIT - math.radians(10.0)
    assert tracker.update(0.0, (1.4, -2.0, 0.0), 0.0, CAMERA) == edge   # robot behind Reachy
    assert tracker.update(0.1, (1.6, -2.0, 0.0), 0.0, CAMERA) == -edge  # and on the other side
    for t in range(70):                     # a minute lost: the sweep stays inside too
        assert abs(tracker.update(0.2 + t, (1.4, -2.0, 0.0), 0.0, CAMERA)) <= edge + 1e-12


def test_a_command_that_would_lose_every_anchor_is_pulled_back_to_keep_one():
    anchor = (3.0, 2.0)                     # 60 degrees left of +x, i.e. pan -30 deg
    robot = (3.0, 0.0, 0.0)                 # pan -68: the anchor is 38 deg out of view there
    plain = HeadTracker(base_facing=FACING).update(0.0, robot, 0.0, CAMERA)
    assert not in_view(plain, anchor) and in_view(plain, robot[:2])
    cmd = HeadTracker(base_facing=FACING, anchors=[anchor]).update(0.0, robot, 0.0, CAMERA)
    assert in_view(cmd, anchor) and in_view(cmd, robot[:2])
    assert plain < cmd < 0.0                # pulled back, not all the way to the anchor


def test_the_robot_wins_when_no_pan_shows_both_it_and_an_anchor():
    robot = (3.0, 0.0, 0.0)
    plain = HeadTracker(base_facing=FACING).update(0.0, robot, 0.0, CAMERA)
    far_anchor = (0.0, 0.0)                 # on the other side of Reachy
    assert HeadTracker(base_facing=FACING, anchors=[far_anchor]).update(
        0.0, robot, 0.0, CAMERA) == plain


def test_an_anchor_already_in_view_changes_nothing():
    robot = (0.3, 0.3, 0.0)
    tracker = HeadTracker(base_facing=FACING, anchors=[(0.0, 0.0)])
    assert tracker.update(0.0, robot, 0.0, CAMERA) == HeadTracker(base_facing=FACING).update(
        0.0, robot, 0.0, CAMERA)


def test_sweeps_outward_after_a_second_without_a_fix_and_returns_with_the_next_one():
    robot = (0.3, 0.3, 0.0)
    tracker = HeadTracker(base_facing=FACING)
    tracker.on_fix(0.0)
    aimed = tracker.update(0.0, robot, 0.0, CAMERA)
    for t in (0.2, 0.6, 1.0):               # no fix for at most 1 s: still aiming
        assert tracker.update(t, robot, 0.0, CAMERA) == aimed
    sweep = [(t, tracker.update(t, robot, 0.0, CAMERA)) for t in np.arange(1.1, 20.0, 0.1)]
    assert sweep[5][1] != aimed             # it starts from the last command and moves off
    reach = [max(abs(c - aimed) for t, c in sweep if lo <= t < lo + 6.0) for lo in (1.1, 7.1, 13.1)]
    assert reach[0] < reach[1] < reach[2]   # wider each pass
    tracker.on_fix(20.0)
    cmd = tracker.update(20.0, robot, 0.0, CAMERA)
    assert abs(wrap(math.atan2(0.9, -1.2) - FACING - cmd)) <= tracker.deadband   # robot in view
    assert tracker.update(20.1, robot, 0.0, CAMERA) == cmd                      # and it holds


def test_base_facing_comes_from_the_first_camera_pose_with_the_head_yaw():
    tracker = HeadTracker(base_facing=math.pi / 2, deadband=0.0)   # the default, far off here
    camera_yaw = math.radians(-151.0)                       # 2026-12-07: camera's yaw in W
    tracker.on_camera(0.0, camera_yaw, head_yaw=math.radians(-6.0))
    assert tracker.base_facing == pytest.approx(math.radians(-145.0))
    # robot straight along the camera's view: pan stays at the head's -6 deg, no swing away
    camera = (0.53, 0.47)
    robot = (camera[0] + math.cos(camera_yaw), camera[1] + math.sin(camera_yaw), 0.0)
    assert tracker.update(0.0, robot, 0.0, camera) == pytest.approx(math.radians(-6.0))


def test_a_long_search_stops_widening():
    robot = (0.3, 0.3, 0.0)
    tracker = HeadTracker(base_facing=FACING)
    tracker.on_fix(0.0)
    aimed = tracker.update(0.0, robot, 0.0, CAMERA)
    # ten minutes with no fix (e.g. Reachy switched off): never more than SWEEP_MAX either side
    cmds = [tracker.update(t, robot, 0.0, CAMERA) for t in np.arange(1.1, 600.0, 0.1)]
    assert max(abs(c - aimed) for c in cmds) <= SWEEP_MAX + 1e-9
    assert max(abs(c - aimed) for c in cmds[-60:]) > SWEEP_MAX - math.radians(1.0)  # still looks


def test_searches_before_there_is_an_estimate():
    tracker = HeadTracker(t0=5.0)
    assert tracker.update(7.0, None, 0.0, None) == search_pan(2.0)
    assert tracker.update(8.0, (0.3, 0.3, 0.0), 0.0, None) == search_pan(3.0)   # no camera pose yet


def test_base_facing_converges_from_20_degrees_off():
    true_facing = FACING
    tracker = HeadTracker(base_facing=true_facing + math.radians(20.0))
    robot, pan, rate = (0.3, 0.3, 0.0), 0.0, math.radians(9.0)    # the head turns at 90 deg/s
    for k in range(40):
        t = 0.1 * k
        tracker.on_fix(t)
        cmd = tracker.update(t, robot, 0.0, CAMERA)
        pan += max(-rate, min(rate, cmd - pan))
        tracker.on_camera(t, true_facing + pan)
    assert abs(wrap(tracker.base_facing - true_facing)) < math.radians(2.0)


def test_base_facing_waits_for_the_command_to_be_steady():
    tracker = HeadTracker(base_facing=FACING + 0.3)
    tracker.update(0.0, (0.3, 0.3, 0.0), 0.0, CAMERA)           # the command changes here
    tracker.on_camera(0.9, FACING + tracker.cmd)
    assert tracker.base_facing == FACING + 0.3
    tracker.on_camera(1.0, FACING + tracker.cmd)
    assert tracker.base_facing == pytest.approx(FACING)


def test_lost_search_follows_the_robot_estimate_through_occlusion():
    tracker = HeadTracker(base_facing=FACING)
    left = (0.3, 0.3, 0.0)
    right = (2.7, 0.3, 0.0)
    aimed = tracker.update(0.0, left, 0.0, CAMERA)
    assert aimed > 0.0
    assert tracker.update(1.1, left, 0.0, CAMERA) == aimed
    assert tracker.update(1.5, right, 0.0, CAMERA) < 0.0


def test_startup_search_respects_a_narrow_pan_limit():
    tracker = HeadTracker(limit=math.radians(25.0))
    assert tracker.update(3.0, None, 0.0, None) == pytest.approx(math.radians(15.0))
    assert tracker.update(9.0, None, 0.0, None) == pytest.approx(math.radians(-15.0))
