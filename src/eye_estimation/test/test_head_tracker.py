import math

from eye_estimation.head_tracker import pan_command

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
