"""Where should Reachy look? Pure Python, no ROS.

BASELINE: point the head at the robot, but only move once the robot has
drifted `deadband` off the image centre. A moving camera blurs the tags, so
fewer, larger head moves give better fixes than constant small ones.

Still to do (workstream C, see SPEC 6.4):
  TODO lead the robot using its velocity from /state, so it stays in view through turns.
  TODO when the robot is lost mid-run: search outward from where the EKF thinks it is.
       (search_pan below only covers start-up, before there is any estimate.)
  TODO keep at least one floor anchor tag in view, or the camera pose goes stale.
  TODO Reachy's body yaw is not continuous: plan around the pan limit, do not hit it.
"""
import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pan_command(robot_xy, camera_xy, base_facing, last_cmd,
                deadband=math.radians(15.0), limit=math.radians(155.0)):
    """Head pan (rad, relative to Reachy's base facing) to command now.

    Returns `last_cmd` unchanged while the robot is within `deadband` of it.
    """
    bearing = math.atan2(robot_xy[1] - camera_xy[1], robot_xy[0] - camera_xy[0])
    want = wrap(bearing - base_facing)
    if abs(wrap(want - last_cmd)) <= deadband:
        return last_cmd
    return max(-limit, min(limit, want))


def search_pan(t, amplitude=math.radians(60.0), period=12.0):
    """Slow side-to-side sweep for when nobody knows where the robot is. `t` in seconds."""
    return amplitude * math.sin(2.0 * math.pi * t / period)
