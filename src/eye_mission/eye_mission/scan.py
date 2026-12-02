"""Read the closest plausible return in the target's angular window."""
import math

import numpy as np


def target_range(ranges, angle_min, angle_step, range_min, range_max, laser_pose, target,
                 half_angle=math.radians(8)):
    if target is None or not math.isfinite(angle_min) or not math.isfinite(angle_step):
        return None
    x, y, yaw = laser_pose
    bearing = math.atan2(target[1] - y, target[0] - x) - yaw
    angles = angle_min + angle_step * np.arange(len(ranges))
    error = (angles - bearing + math.pi) % (2 * math.pi) - math.pi
    ranges = np.asarray(ranges, dtype=float)
    near = (np.abs(error) <= half_angle) & np.isfinite(ranges)
    near &= (range_min <= ranges) & (ranges < range_max)
    if not near.any():
        return None
    return float(ranges[near].min())
