import math

import pytest

from eye_perception.tag_follower import TagFollower, bearing, tag_column

FX, CX = 900.0, 640.0
DEG = math.radians


def at(direction, head_yaw=0.0):
    """Image column of a tag in `direction` (rad) seen with the head at head_yaw."""
    return CX - FX * math.tan(direction - head_yaw)


def test_bearing_is_positive_left_of_centre():
    assert bearing(CX, FX, CX) == 0.0
    assert bearing(CX - 100, FX, CX) > 0          # left in the image = counter-clockwise
    assert bearing(CX + 100, FX, CX) == pytest.approx(-math.atan(100 / FX))


def test_turns_toward_the_tag_in_limited_steps():
    f = TagFollower(gain=1.0, max_step=DEG(8), lead=0.0)
    assert f.update(0.0, 0.0, at(DEG(30)), FX, CX) == pytest.approx(DEG(8))   # one step, not 30
    assert f.update(0.1, 0.0, at(DEG(30)), FX, CX) == pytest.approx(DEG(16))  # old yaw: keeps going


def test_uses_the_head_yaw_at_capture():
    f = TagFollower(gain=1.0, max_step=DEG(90), pan_range=DEG(90), deadband=0.0, lead=0.0)
    f.update(0.0, 0.0, CX, FX, CX)
    # head was at 20 deg when this frame was taken, tag dead centre: the robot is at 20 deg
    assert f.update(0.1, DEG(20), CX, FX, CX) == pytest.approx(DEG(20))


def test_small_misses_are_ignored():
    f = TagFollower(deadband=DEG(4))
    assert f.update(0.0, 0.0, at(DEG(3)), FX, CX) is None


def test_aims_ahead_of_a_moving_tag():
    f = TagFollower(gain=1.0, max_step=DEG(90), deadband=0.0, lead=0.5)
    for k in range(10):                            # robot moving left at 20 deg/s
        cmd = f.update(0.1 * k, 0.0, at(DEG(2.0 * k)), FX, CX)
    assert cmd > DEG(18)                           # ahead of where it was last seen
    assert cmd < DEG(18 + 10) + 1e-9               # but no further than lead * speed


def test_holds_still_when_just_lost():
    f = TagFollower(lost_after=1.0)
    f.update(0.0, 0.0, at(DEG(20)), FX, CX)
    assert f.update(0.5, 0.0, None, FX, CX) is None


def test_sweeps_around_the_last_sighting_when_lost():
    f = TagFollower(lost_after=1.0, sweep_step=DEG(20), sweep_period=4.0, max_step=DEG(90),
                    deadband=0.0, gain=1.0, lead=0.0)
    f.update(0.0, 0.0, at(DEG(30)), FX, CX)
    assert f.cmd == pytest.approx(DEG(30))
    cmds = []
    for k in range(1, 40):                         # 1 s .. 4.9 s after the last sighting
        out = f.update(1.0 + 0.1 * k, f.cmd, None, FX, CX)
        cmds.append(f.cmd if out is None else out)
    assert max(cmds) == pytest.approx(DEG(50), abs=DEG(1))   # +-20 deg around 30
    assert min(cmds) == pytest.approx(DEG(10), abs=DEG(1))
    later = [f.update(5.0 + 0.1 * k, f.cmd, None, FX, CX) for k in range(40)]
    assert max(c for c in later if c is not None) > DEG(60)  # wider on the next pass


def test_sweep_ends_when_the_tag_is_found():
    f = TagFollower(lost_after=1.0, lead=0.0, gain=1.0, max_step=DEG(90), deadband=0.0)
    f.update(0.0, 0.0, at(DEG(10)), FX, CX)
    f.update(2.0, 0.0, None, FX, CX)
    assert f.update(2.1, 0.0, at(DEG(-5)), FX, CX) == pytest.approx(DEG(-5))


def test_stays_within_range_of_where_it_started():
    f = TagFollower(pan_range=DEG(60), max_step=DEG(90), gain=1.0, lead=0.0)
    start = DEG(-145)                              # wherever the head happened to be
    cmd = None
    for k in range(10):
        out = f.update(0.1 * k, start, at(DEG(-80)), FX, CX)
        cmd = out if out is not None else cmd
    assert cmd == pytest.approx(start - DEG(60))
    assert f.update(1.1, start, at(DEG(-80)), FX, CX) is None   # pinned: nothing new to send


def test_tag_column_picks_the_biggest_robot_tag():
    small = [(100, 100), (110, 100), (110, 110), (100, 110)]
    big = [(500, 300), (560, 300), (560, 360), (500, 360)]
    anchor = [(0, 0), (400, 0), (400, 400), (0, 400)]
    assert tag_column({0: small, 2: big, 10: anchor}, {0, 1, 2, 3, 4}) == pytest.approx(530)
    assert tag_column({10: anchor}, {0, 1, 2, 3, 4}) is None
