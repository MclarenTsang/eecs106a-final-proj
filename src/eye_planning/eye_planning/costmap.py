"""Costmap helpers. Pure numpy, no ROS.

Layers: the eye's obstacle grid (remembered between frames) and, when given one, LidarMap, a
log-odds map built from /scan at the fused pose. Both are inflated by the robot radius.

Still to do (workstream D, see SPEC 6.5 and 6.8):
  TODO unknown cells should only be passable once the LiDAR has cleared them (SPEC 6.5). Not
       done: it leaves the robot with no route to a goal it has not seen yet, so it needs
       frontier replanning first (issue #17). Unknown cells stay passable.
"""
import math
from dataclasses import dataclass

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1

# Log-odds steps for one scan, the clamp, and the probability thresholds (SPEC 6.8).
# One hit marks a cell occupied; two passes clear it. A cell seen free for a long time still
# takes a few hits to flip, which keeps range noise from flickering the wall.
HIT, MISS, CLAMP = 1.0, 0.45, 3.0
OCCUPIED_ABOVE = math.log(0.7 / 0.3)
FREE_BELOW = math.log(0.3 / 0.7)
# A LiDAR hit this close (m) to a box the eye marks, or to the arena edge, is not added: it is
# that box (or the wall), shifted by the heading error of the pose it was traced from (4 degrees
# at 2 m is 14 cm, but hits are seen mostly within 1 m: about 7 cm, plus a few cm of position
# error).
EYE_COVERS = 0.125
# Every scan, everything is forgotten a little: a hit nobody sees again (a box that was moved
# out of sight) fades in about 8 s at 5 Hz, and the planner stops routing around a ghost.
DECAY = 0.97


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
    beam ends in, and fades everything a little (DECAY). The LiDAR resolves what the eye
    cannot: boxes behind other boxes (SPEC 6.8, mapping).
    """

    def __init__(self, shape, resolution, origin=(0.0, 0.0)):
        self.shape = tuple(shape)
        self.resolution = resolution
        self.origin = tuple(origin)
        self.logodds = np.zeros(self.shape)
        ny, nx = self.shape
        self._x, self._y = np.meshgrid(origin[0] + (np.arange(nx) + 0.5) * resolution,
                                       origin[1] + (np.arange(ny) + 0.5) * resolution)

    def update(self, pose, ranges, angle_increment, range_min, range_max, angle_min=0.0):
        """Add one scan taken at `pose` (x, y, yaw in W; the LiDAR sits on the axle).

        Beam i points at angle_min + i * angle_increment from the robot's heading and the scan
        goes all the way round. `inf` (or beyond range_max) means free up to range_max and no
        hit; NaN and ranges below range_min are ignored.

        Done per cell, not per ray: a cell takes the range of the beam nearest its bearing, so
        no cell between two beams is skipped. Far from the robot the beams are further apart
        than a cell, so tracing only the cells each ray crosses would leave holes.
        """
        ranges = np.asarray(ranges, dtype=float)
        n, res = len(ranges), self.resolution
        valid = ~np.isnan(ranges) & (ranges >= range_min)
        hit = valid & (ranges < range_max)
        # Where the free space along each beam stops: a cell short of the hit, or range_max.
        reach = np.where(valid, np.where(hit, ranges, range_max + res), -np.inf)

        dx, dy = self._x - pose[0], self._y - pose[1]
        turns = (np.arctan2(dy, dx) - pose[2] - angle_min) % (2 * math.pi) / angle_increment
        beam = np.rint(turns).astype(int) % n
        delta = np.where(np.hypot(dx, dy) < reach[beam] - res, -MISS, 0.0)

        angle = pose[2] + angle_min + np.arange(n)[hit] * angle_increment
        ix = np.floor((pose[0] + ranges[hit] * np.cos(angle) - self.origin[0]) / res).astype(int)
        iy = np.floor((pose[1] + ranges[hit] * np.sin(angle) - self.origin[1]) / res).astype(int)
        ny, nx = self.shape
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        delta[iy[inside], ix[inside]] = HIT          # once per scan, however many beams end here
        self.logodds = np.clip(self.logodds * DECAY + delta, -CLAMP, CLAMP)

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


def mark(marks, grid, points):
    """Set the cells under `points` (N x 2, in W) in the boolean mask `marks`.

    Used when the controller gets stuck and sends the LiDAR hits it stopped in
    front of (eye_control/recovery.py). The marks stay for the rest of the run.
    Pass marks=None to start a new mask. Points outside the grid are ignored.
    """
    if marks is None or marks.shape != grid.data.shape:
        marks = np.zeros(grid.data.shape, dtype=bool)
    ny, nx = grid.data.shape
    for x, y in np.atleast_2d(np.asarray(points, dtype=float)).reshape(-1, 2):
        ix, iy = grid.to_cell(x, y)
        if 0 <= ix < nx and 0 <= iy < ny:
            marks[iy, ix] = True
    return marks


def build_cost(grid, robot_radius=0.105, margin=0.075, k=3.0, lam=0.08, unknown_cost=2.0,
               extra=None, lidar=None):
    """Returns (blocked, cost): where the robot centre may not go, and the price of each other cell.

    Beyond the blocked zone a cell costs 1 + k * exp(-d / lam), d being its distance from the zone's
    edge: the dearest cells are next to it and the price is gone within about 3 * lam. d is
    measured from the zone, not the obstacle, so k is the extra price at the zone's edge whatever
    the robot's size. k * lam = 0.24 m is what the old flat ring added (2 over 0.12 m). Unknown
    cells cost `unknown_cost` times more.

    `extra` is an optional boolean mask of more occupied cells, e.g. from mark().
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
    cost[grid.data == UNKNOWN] *= unknown_cost
    return blocked, cost
