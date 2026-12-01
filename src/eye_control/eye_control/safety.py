"""LiDAR speed scaling and stop, and the last check on every command. Pure numpy, no ROS.

The planner works from a map that can be late or wrong. This is the last line
of defence: look straight ahead with the LiDAR and slow down or stop. Every
command then goes through CommandLimiter, so /cmd_vel never asks the base for
more speed or acceleration than it has.
"""
import math

import numpy as np


def beam_angles(n, angle_min=0.0, angle_increment=None):
    """Angle of each beam in the robot frame, wrapped to [-pi, pi).

    Defaults to the TurtleBot3 LDS layout: beam i at i * 2 pi / n.
    """
    if angle_increment is None:
        angle_increment = 2 * math.pi / n
    return (angle_min + np.arange(n) * angle_increment + math.pi) % (2 * math.pi) - math.pi


def clearance(ranges, direction=0.0, cone=math.radians(30.0), range_min=0.12,
              angle_min=0.0, angle_increment=None):
    """Smallest valid range within +/- cone of `direction` (0 = straight ahead, pi = behind).

    Returns inf if no beam in the cone has a return.
    """
    ranges = np.asarray(ranges, dtype=float)
    off = beam_angles(len(ranges), angle_min, angle_increment) - direction
    off = (off + math.pi) % (2 * math.pi) - math.pi
    valid = (np.abs(off) <= cone) & np.isfinite(ranges) & (ranges >= range_min)
    return float(ranges[valid].min()) if valid.any() else math.inf


def forward_clearance(ranges, cone=math.radians(30.0), range_min=0.12,
                      angle_min=0.0, angle_increment=None):
    """Smallest valid range within +/- cone of straight ahead."""
    return clearance(ranges, 0.0, cone, range_min, angle_min, angle_increment)


def speed_scale(clearance, stop=0.20, slow=0.50):
    """0 inside `stop` metres, 1 beyond `slow`, linear in between. Measured from the robot centre."""
    return float(np.clip((clearance - stop) / (slow - stop), 0.0, 1.0))


def lidar_points(ranges, pose, max_range=0.6, half_angle=math.pi / 2, range_min=0.12,
                 angle_min=0.0, angle_increment=None):
    """LiDAR hits within `max_range` and +/- `half_angle` of straight ahead, as (N, 2) points in W.

    Sent with a replan request after a recovery, so the planner can keep out of
    whatever the LiDAR stopped in front of. Assumes the LiDAR sits on the axle.
    """
    ranges = np.asarray(ranges, dtype=float)
    angles = beam_angles(len(ranges), angle_min, angle_increment)
    keep = (np.isfinite(ranges) & (ranges > range_min) & (ranges <= max_range)
            & (np.abs(angles) <= half_angle))
    a = pose[2] + angles[keep]
    r = ranges[keep]
    return np.stack([pose[0] + r * np.cos(a), pose[1] + r * np.sin(a)], axis=1)


class CommandLimiter:
    """The last step before /cmd_vel.

    Clips v to [-v_reverse, v_max] and w to +/- w_max, then limits how much
    either may change since the previous command (a_max, alpha_max). Feed it
    every command, stops included, at the rate you publish.
    """

    def __init__(self, limits):
        self.lim = limits
        self.v = 0.0
        self.w = 0.0

    def reset(self):
        self.v = self.w = 0.0

    def __call__(self, v, w, dt):
        lim = self.lim
        v = float(np.clip(v, -lim.v_reverse, lim.v_max))
        w = float(np.clip(w, -lim.w_max, lim.w_max))
        self.v = float(np.clip(v, self.v - lim.a_max * dt, self.v + lim.a_max * dt))
        self.w = float(np.clip(w, self.w - lim.alpha_max * dt, self.w + lim.alpha_max * dt))
        return self.v, self.w
