"""Costmap helpers. Pure numpy, no ROS.

Layers: the eye's obstacle grid (remembered between frames) and, when given one, LidarMap, a
log-odds map built from /scan at the fused pose. Both are inflated by the robot radius.

Unknown cells cost more until LiDAR clears them. The planner can also require
observed free space and approach the frontier in stages.
"""
import math
from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1

# Log-odds steps for one scan, the clamp, and the probability thresholds (SPEC 6.8).
# One hit is not enough: from unknown it adds 0.6, under the 0.85 threshold, so a stray return or
# one smeared by pose error stays harmless. Two scans in a row mark the cell (0.6 * 0.97 + 0.6 =
# 1.18). A cell seen free for a long time (clamped at -3) takes 7 hits in a row to flip: 6 reach
# 0.84, just short. A saturated cell (+3) stops being occupied after 5 passes that see through it,
# and reads free after 8. Hits that are not repeated fade by themselves (DECAY, below).
HIT, MISS, CLAMP = 0.6, 0.45, 3.0
OCCUPIED_ABOVE = math.log(0.7 / 0.3)
FREE_BELOW = math.log(0.3 / 0.7)
# A LiDAR hit this close (m) to a box the eye marks, or to the arena edge, is not added: it is
# that box (or the wall), shifted by the heading error of the pose it was traced from (4 degrees
# at 2 m is 14 cm, but hits are seen mostly within 1 m: about 7 cm, plus a few cm of position
# error).
EYE_COVERS = 0.125
# Every scan, everything is forgotten a little: a cell marked by two hits that nobody sees again
# (a box that was moved out of sight) is no longer occupied after 11 scans, about 2 s at 5 Hz, and
# the planner stops routing around a ghost.
DECAY = 0.97


def laser_pose(base_pose, extrinsic):
    """World pose of the laser, given its fixed (x, y, yaw) in the axle frame."""
    x, y, yaw = base_pose
    dx, dy, dyaw = extrinsic
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * dx - s * dy, y + s * dx + c * dy, yaw + dyaw


class PoseHistory:
    """Recent timestamped axle poses; interpolate only within the sampled interval."""

    def __init__(self, duration=2.0):
        self.duration = duration
        self.stamps = []
        self.poses = []

    def add(self, stamp, pose):
        i = bisect_left(self.stamps, stamp)
        if i < len(self.stamps) and self.stamps[i] == stamp:
            self.poses[i] = tuple(pose)
        else:
            self.stamps.insert(i, stamp)
            self.poses.insert(i, tuple(pose))
        cutoff = bisect_left(self.stamps, self.stamps[-1] - self.duration)
        del self.stamps[:cutoff]
        del self.poses[:cutoff]

    def at(self, stamp):
        i = bisect_left(self.stamps, stamp)
        if i < len(self.stamps) and self.stamps[i] == stamp:
            return self.poses[i]
        if not 0 < i < len(self.stamps):
            return None
        dt = self.stamps[i] - self.stamps[i - 1]
        if dt > self.duration:
            return None
        ratio = (stamp - self.stamps[i - 1]) / dt
        x, y, yaw = self.poses[i - 1]
        nx, ny, nyaw = self.poses[i]
        turn = math.remainder(nyaw - yaw, math.tau)
        return x + ratio * (nx - x), y + ratio * (ny - y), yaw + ratio * turn


@dataclass
class Grid:
    data: np.ndarray               # int8 [ny, nx], same values as nav_msgs/OccupancyGrid
    resolution: float
    origin: tuple = (0.0, 0.0)     # world position of the corner of cell (0, 0)

    def to_cell(self, x, y):
        return (int((x - self.origin[0]) // self.resolution),
                int((y - self.origin[1]) // self.resolution))

    def to_world(self, ix, iy):
        return (self.origin[0] + (ix + 0.5) * self.resolution,
                self.origin[1] + (iy + 0.5) * self.resolution)

    def inside(self, ix, iy):
        ny, nx = self.data.shape
        return 0 <= ix < nx and 0 <= iy < ny


class LidarMap:
    """Log-odds occupancy from LiDAR scans, on the same cells as the eye's grid.

    0 is unknown. Each scan lowers the cells its beams pass through and raises the cell each
    beam ends in, and fades everything a little (`decay`, DECAY by default). The LiDAR resolves what the eye
    cannot: boxes behind other boxes (SPEC 6.8, mapping).
    """

    def __init__(self, shape, resolution, origin=(0.0, 0.0), decay=DECAY):
        self.shape = tuple(shape)
        self.resolution = resolution
        self.origin = tuple(origin)
        self.decay = decay                       # 1.0: nothing is forgotten (a picture of the room)
        self.logodds = np.zeros(self.shape)
        ny, nx = self.shape
        self._x, self._y = np.meshgrid(origin[0] + (np.arange(nx) + 0.5) * resolution,
                                       origin[1] + (np.arange(ny) + 0.5) * resolution)

    def update(self, pose, ranges, angle_increment, range_min, range_max, angle_min=0.0):
        """Add one scan taken at the laser's world `pose` (x, y, yaw).

        Beam i points at angle_min + i * angle_increment in the laser frame. Positive infinity
        and `range_max` mean free up to range_max. Other values outside the range are ignored.

        Done per cell, not per ray: a cell takes the range of the beam nearest its bearing, so
        no cell between two beams is skipped. Far from the robot the beams are further apart
        than a cell, so tracing only the cells each ray crosses would leave holes.
        """
        ranges = np.asarray(ranges, dtype=float)
        n, res = len(ranges), self.resolution
        if (not n or not math.isfinite(angle_min) or not math.isfinite(angle_increment) or
                not angle_increment or not 0.0 <= range_min < range_max < math.inf):
            return
        hit = (ranges >= range_min) & (ranges < range_max)
        clear = np.isposinf(ranges) | (ranges == range_max)
        # Where the free space along each beam stops: a cell short of the hit, or range_max.
        reach = np.where(hit, ranges, np.where(clear, range_max + res, -np.inf))

        dx, dy = self._x - pose[0], self._y - pose[1]
        step = abs(angle_increment)
        bearing = (np.arctan2(dy, dx) - pose[2] - angle_min) * math.copysign(1, angle_increment)
        # Unwrap into the scan's coverage, including half a beam on either end. The modulo is
        # over a full turn, so a bearing outside a partial scan never aliases to a distant beam.
        offset = (bearing + step / 2) % math.tau - step / 2
        beam = np.floor(offset / step + 0.5).astype(int)
        covered = (beam >= 0) & (beam < n)
        delta = np.where(covered & (np.hypot(dx, dy) < reach[np.clip(beam, 0, n - 1)] - res),
                         -MISS, 0.0)

        angle = pose[2] + angle_min + np.arange(n)[hit] * angle_increment
        ix = np.floor((pose[0] + ranges[hit] * np.cos(angle) - self.origin[0]) / res).astype(int)
        iy = np.floor((pose[1] + ranges[hit] * np.sin(angle) - self.origin[1]) / res).astype(int)
        ny, nx = self.shape
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        delta[iy[inside], ix[inside]] = HIT          # once per scan, however many beams end here
        self.logodds = np.clip(self.logodds * self.decay + delta, -CLAMP, CLAMP)

    def occupied(self):
        return self.logodds > OCCUPIED_ABOVE

    def free(self):
        return self.logodds < FREE_BELOW

    def percent(self):
        """Occupancy probability 0-100 as nav_msgs/OccupancyGrid has it, -1 where never seen.

        Rounded up, so that `> 70` (log(0.7 / 0.3), OCCUPIED_ABOVE) is exactly occupied().
        """
        percent = np.ceil(100.0 / (1.0 + np.exp(-self.logodds))).astype(np.int8)
        percent[self.logodds == 0.0] = UNKNOWN
        return percent


def remember(memory, new):
    """Keep the last known value of every cell. The eye only sees part of the arena at a time."""
    if memory is None or memory.shape != new.shape:
        return new.copy()
    return np.where(new != UNKNOWN, new, memory)


def remember_for(memory, seen_at, new, now, hold=20.0):
    """remember(), but a cell not seen for `hold` seconds goes back to unknown. Returns
    (memory, seen_at). Reachy marks cells unknown when they are out of the picture or behind
    something; kept forever, an object that was moved or a misread stayed in the planner's map
    long after it was gone from Reachy's (2026-12-09)."""
    known = new != UNKNOWN
    if memory is None or memory.shape != new.shape:
        return new.copy(), np.where(known, now, -np.inf)
    memory = np.where(known, new, memory)
    seen_at = np.where(known, now, seen_at)
    memory[now - seen_at > hold] = UNKNOWN
    return memory, seen_at


def inflate(mask, radius_cells, border=True):
    """Grow a boolean mask by a disc. With border=True the grid edge counts as an obstacle."""
    r = int(np.ceil(radius_cells))
    padded = np.pad(mask, r, constant_values=border)
    out = np.zeros_like(mask)
    ny, nx = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= radius_cells * radius_cells:
                out |= padded[r + dy:r + dy + ny, r + dx:r + dx + nx]
    return out


def mark(marks, grid, points, stamp=0.0):
    """Record the time `stamp` for the cells under `points` (N x 2, in W) in `marks`.

    Used when the controller gets stuck and sends the LiDAR hits it stopped in
    front of (eye_control/recovery.py). `marks` is a float array [ny, nx]: the time each cell was
    last marked, -inf where never. Marking a cell again refreshes it. Nothing expires here: the
    caller picks how long a mark counts, with marked(). Pass marks=None to start a new array.
    Points outside the grid are ignored.
    """
    if marks is None or marks.shape != grid.data.shape:
        marks = np.full(grid.data.shape, -np.inf)
    ny, nx = grid.data.shape
    for x, y in np.atleast_2d(np.asarray(points, dtype=float)).reshape(-1, 2):
        ix, iy = grid.to_cell(x, y)
        if 0 <= ix < nx and 0 <= iy < ny:
            marks[iy, ix] = stamp
    return marks


def marked(marks, now, lifetime=math.inf):
    """Boolean mask of the cells marked within the last `lifetime` seconds, None without marks."""
    if marks is None:
        return None
    return (marks > -math.inf) & (now - marks <= lifetime)


def unknown_cells(grid, lidar=None):
    unknown = grid.data == UNKNOWN
    return unknown if lidar is None else unknown & ~lidar.free()


def build_cost(grid, robot_radius=0.105, margin=0.075, k=3.0, lam=0.08, unknown_cost=2.0,
               extra=None, lidar=None):
    """Returns (blocked, cost): where the robot centre may not go, and the price of each other cell.

    Beyond the blocked zone a cell costs 1 + k * exp(-d / lam), d being its distance from the zone's
    edge: the dearest cells are next to it and the price is gone within about 3 * lam. d is
    measured from the zone, not the obstacle, so k is the extra price at the zone's edge whatever
    the robot's size. k * lam = 0.24 m is what the old flat ring added (2 over 0.12 m). Unknown
    cells cost `unknown_cost` times more.

    `extra` is an optional boolean mask of more occupied cells, e.g. marked(marks, now, lifetime).
    `lidar` is an optional LidarMap. Its hits count as occupied. Unknown cells stay passable.
    """
    occupied = grid.data == OCCUPIED
    if extra is not None and extra.shape == occupied.shape:
        occupied = occupied | extra
    if lidar is not None:
        # Hits next to a box the eye marks would thicken it and close the gaps between boxes.
        # The same goes for the arena edge, which is already blocked: hits on a wall there
        # closed the last gap beside it and the planner replanned on every scan (`replan`).
        covered = inflate(grid.data == OCCUPIED, EYE_COVERS / grid.resolution)
        occupied = occupied | (lidar.occupied() & ~covered)
    blocked = inflate(occupied, (robot_radius + margin) / grid.resolution)
    cost = np.ones(grid.data.shape)
    # One ring per step beyond the zone, steps alternating up-down-left-right and with diagonals:
    # each is a cell wide in a straight line and at most 6 % more on the diagonals, and much
    # cheaper than inflating the obstacles by a bigger disc for every ring.
    inner = blocked
    for step in range(1, math.ceil(3 * lam / grid.resolution) + 1):
        outer = inflate(inner, 1.0 if step % 2 else 1.5, border=False)
        cost[outer & ~inner] = 1.0 + k * math.exp(-step * grid.resolution / lam)
        inner = outer
    cost[unknown_cells(grid, lidar)] *= unknown_cost
    return blocked, cost
