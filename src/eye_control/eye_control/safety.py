"""LiDAR speed scaling and stop. Pure numpy, no ROS.

The planner works from a map that can be late or wrong. This is the last line
of defence: look straight ahead with the LiDAR and slow down or stop.
"""
import math

import numpy as np


def forward_clearance(ranges, cone=math.radians(30.0), range_min=0.12):
    """Smallest valid range within +/- cone of straight ahead.

    Beam i is at angle i * 2 pi / n in the robot frame (TurtleBot3 LDS layout).
    Returns inf if no beam in the cone has a return.
    """
    ranges = np.asarray(ranges, dtype=float)
    n = len(ranges)
    angles = (np.arange(n) * 2 * math.pi / n + math.pi) % (2 * math.pi) - math.pi
    valid = (np.abs(angles) <= cone) & np.isfinite(ranges) & (ranges > range_min)
    return float(ranges[valid].min()) if valid.any() else math.inf


def speed_scale(clearance, stop=0.20, slow=0.50):
    """0 inside `stop` metres, 1 beyond `slow`, linear in between. Measured from the robot centre."""
    return float(np.clip((clearance - stop) / (slow - stop), 0.0, 1.0))
