"""LiDAR speed scaling and stop, and the last check on every command. Pure numpy, no ROS.

The planner works from a map that can be late or wrong. Look straight ahead
with the LiDAR and slow down or stop. CommandLimiter bounds speed and slew when
tracking; a loss of control authority can bypass its ramp with an immediate zero.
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


def near_goal(pose_xy, goal, endpoint, distance=0.50):
    """The robot is within `distance` of the goal and its route ends at the goal."""
    return not (pose_xy is None or goal is None or endpoint is None
                or math.dist(endpoint, goal) > 1e-6 or math.dist(pose_xy, goal) >= distance)


def stop_distance_for(pose_xy, goal, endpoint, stop=0.20, goal_stop=0.12, slow=0.50):
    """The LiDAR stop distance to use now: `goal_stop` near the goal (near_goal), else `stop`.
    object_goal_node sends goals with the robot's front 2 cm from the object, and the normal
    0.20 m stop would hold the robot short of that in front of anything the LiDAR sees, like a
    bottle."""
    return goal_stop if near_goal(pose_xy, goal, endpoint, slow) else stop


def _scan_geometry(ranges, range_min, range_max, angle_min, angle_increment, laser):
    ranges = np.asarray(ranges, dtype=float)
    if (not len(ranges) or not math.isfinite(angle_min) or
            (angle_increment is not None and
             (not math.isfinite(angle_increment) or angle_increment == 0.0)) or
            not math.isfinite(range_min) or not 0.0 <= range_min < range_max):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    valid = np.isposinf(ranges) | ((ranges >= range_min) & (ranges <= range_max))
    angles = beam_angles(len(ranges), angle_min, angle_increment)[valid] + laser[2]
    rays = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    ranges = ranges[valid]
    points = np.asarray(laser[:2]) + np.where(np.isfinite(ranges), ranges, 0.0)[:, None] * rays
    return points, rays, ranges


def scan_clearances(ranges, *, range_min=0.12, range_max=math.inf, angle_min=0.0,
                    angle_increment=None, laser=(0.0, 0.0, 0.0), stop_distance=0.20):
    """Axle-relative front/rear clearance, or None for a cone with no observation.

    `laser` is the fixed (x, y, yaw) of the scanner in the axle frame. Hits are assigned
    by their axle-relative bearing. A clear ray must reach the stopping circle in the cone.
    """
    points, rays, ranges = _scan_geometry(ranges, range_min, range_max, angle_min,
                                           angle_increment, laser)
    offset = np.asarray(laser[:2])
    dot = rays @ offset
    disc = dot ** 2 + stop_distance ** 2 - offset @ offset
    reach = -dot + np.sqrt(np.maximum(0.0, disc))
    crosses = (disc >= 0.0) & (reach >= range_min) & (reach <= np.minimum(ranges, range_max))
    circle_points = offset + reach[:, None] * rays
    cone = math.tan(math.radians(30.0))

    def inside(positions, sign):
        x, y = positions.T
        return (sign * x >= 0.0) & (np.abs(y) <= cone * sign * x)

    clearances = []
    for sign in (1.0, -1.0):
        hits = (ranges < range_max) & inside(points, sign)
        if hits.any():
            clearances.append(float(np.linalg.norm(points[hits], axis=1).min()))
        elif (crosses & inside(circle_points, sign)).any():
            clearances.append(math.inf)
        else:
            clearances.append(None)
    return tuple(clearances)


def localization_scale(cov, *, xy_slow=0.05, xy_stop=0.15,
                       yaw_slow=math.radians(10.0), yaw_stop=math.radians(30.0)):
    """Speed scale from planar (x, y, yaw) covariance; unusable covariance means stop."""
    cov = np.asarray(cov, dtype=float)
    if (cov.shape != (3, 3) or not np.isfinite(cov).all() or
            not np.allclose(cov, cov.T, rtol=1e-6, atol=1e-10)):
        return 0.0
    if np.linalg.eigvalsh(cov)[0] <= 0.0:
        return 0.0
    xy = math.sqrt(np.linalg.eigvalsh(cov[:2, :2])[-1])
    yaw = math.sqrt(cov[2, 2])
    return min(speed_scale(xy_stop - xy, 0.0, xy_stop - xy_slow),
               speed_scale(yaw_stop - yaw, 0.0, yaw_stop - yaw_slow))


def lidar_points(ranges, pose, max_range=0.6, half_angle=math.pi / 2, range_min=0.12,
                 angle_min=0.0, angle_increment=None, *, range_max=math.inf,
                 laser=(0.0, 0.0, 0.0)):
    """LiDAR hits within `max_range` and +/- `half_angle` of straight ahead, as (N, 2) points in W.

    Sent with a replan request after a recovery, so the planner can keep out of
    whatever the LiDAR stopped in front of.
    """
    points, _, ranges = _scan_geometry(ranges, range_min, range_max, angle_min,
                                        angle_increment, laser)
    angles = np.arctan2(points[:, 1], points[:, 0])
    keep = ((ranges < range_max) & (np.linalg.norm(points, axis=1) <= max_range)
            & (np.abs(angles) <= half_angle))
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points[keep] @ np.array([[c, s], [-s, c]]) + pose[:2]


class CommandLimiter:
    """The last step before /cmd_vel.

    Clips v to [-v_reverse, v_max] and w to +/- w_max, then limits how much
    either may change since the previous command (a_max, alpha_max). Reset when
    a higher-priority interlock commands an immediate stop.
    """

    def __init__(self, limits):
        self.lim = limits
        self.v = 0.0
        self.w = 0.0

    def reset(self):
        self.v = self.w = 0.0

    def __call__(self, v, w, dt, *, forward_allowed=True, reverse_allowed=True):
        """Brake immediately in a newly blocked direction before allowing a reversal."""
        lim = self.lim
        v = float(np.clip(v, -lim.v_reverse if reverse_allowed else 0.0,
                          lim.v_max if forward_allowed else 0.0))
        w = float(np.clip(w, -lim.w_max, lim.w_max))
        if (self.v > 0.0 and not forward_allowed) or (self.v < 0.0 and not reverse_allowed):
            self.v = 0.0
        else:
            self.v = float(np.clip(v, self.v - lim.a_max * dt, self.v + lim.a_max * dt))
        self.w = float(np.clip(w, self.w - lim.alpha_max * dt, self.w + lim.alpha_max * dt))
        return self.v, self.w
