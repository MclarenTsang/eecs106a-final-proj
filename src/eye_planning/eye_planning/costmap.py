"""Costmap helpers. Pure numpy, no ROS.

BASELINE: one layer (the eye's obstacle grid, remembered between frames),
inflated by the robot radius.

Still to do (workstream D, see SPEC 6.5 and 6.8):
  TODO LiDAR layer: log-odds map from /scan rays cast from /state.
  TODO unknown cells should only be passable once the LiDAR has cleared them.
  TODO a smooth cost falloff instead of the single soft ring used here.
"""
from dataclasses import dataclass

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1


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


def build_cost(grid, robot_radius=0.105, margin=0.075, soft=0.12, soft_cost=3.0, unknown_cost=2.0,
               extra=None):
    """Returns (blocked, cost): where the robot centre may not go, and the price of each other cell.

    `extra` is an optional boolean mask of more occupied cells, e.g. from mark().
    """
    occupied = grid.data == OCCUPIED
    if extra is not None and extra.shape == occupied.shape:
        occupied = occupied | extra
    hard = (robot_radius + margin) / grid.resolution
    blocked = inflate(occupied, hard)
    near = inflate(occupied, hard + soft / grid.resolution) & ~blocked
    cost = np.ones(grid.data.shape)
    cost[near] = soft_cost
    cost[grid.data == UNKNOWN] *= unknown_cost
    return blocked, cost
