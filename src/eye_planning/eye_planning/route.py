"""Route choice by clearance. Pure Python, no ROS.

plan_route() tries the normal clearance first. If that does not reach the goal it tries a tight
one (the robot is 0.21 m wide, so gaps the normal clearance closes are often drivable), and keeps
whichever route is better. The tight tier is only for passing gaps: when the goal itself lies in
the normal keep-out zone it is not tried, because the controller stops 0.20 m from an obstacle
in front of it and would never reach a goal that close to one. If no route reaches the goal,
plan() has already stopped at the reachable cell nearest it, and that is the route returned.
"""
import math
from dataclasses import dataclass

import numpy as np

from .astar import plan
from .costmap import build_cost


@dataclass
class Route:
    cells: list | None        # as plan() returns them; None when there is no route
    points: list | None       # as plan() returns them; None when there is no route
    blocked: np.ndarray       # the keep-out zone this route was planned on (from build_cost)
    cost: np.ndarray          # the cell prices it was planned on
    margin: float             # the margin that zone was built with
    shortfall: float          # m from the route's last point to the goal; math.inf with no route

    @property
    def reaches_goal(self):
        return self.shortfall <= 1e-9


def better(new, old, gain=0.05):
    """Whether `new` should replace `old`: it has a route where `old` has none, it reaches the goal
    where `old` does not, it keeps more clearance among routes that both reach it, or it gets at
    least `gain` m closer when neither does."""
    if new.points is None:
        return False
    if old is None or old.points is None:
        return True
    if new.reaches_goal != old.reaches_goal:
        return new.reaches_goal
    if new.reaches_goal:
        return new.margin > old.margin
    return new.shortfall < old.shortfall - gain


def _attempt(grid, margin, start_xy, goal_xy, robot_radius, k, lam, extra, lidar, unknown):
    blocked, cost = build_cost(grid, robot_radius, margin, k, lam, extra=extra, lidar=lidar)
    cells, points = plan(grid, blocked, cost, start_xy, goal_xy, unknown=unknown)
    shortfall = math.inf if points is None else math.dist(points[-1], goal_xy)
    return Route(cells, points, blocked, cost, margin, shortfall)


def plan_route(grid, start_xy, goal_xy, *, robot_radius=0.105, margin=0.075, tight_margin=0.05,
               k=3.0, lam=0.08, extra=None, lidar=None, unknown=None):
    """Route to `goal_xy` at the normal margin, else at `tight_margin`, else as near as possible.

    The tight margin is for passing gaps only. It is not tried when the goal cell is in the normal
    keep-out zone or off the grid, nor when `unknown` is given: a route through a gap nobody has
    seen in full is not worth squeezing.
    """
    normal = _attempt(grid, margin, start_xy, goal_xy, robot_radius, k, lam, extra, lidar, unknown)
    if normal.reaches_goal or not tight_margin < margin or unknown is not None:
        return normal
    ix, iy = grid.to_cell(*goal_xy)
    if not grid.inside(ix, iy) or normal.blocked[iy, ix]:
        return normal
    tight = _attempt(grid, tight_margin, start_xy, goal_xy, robot_radius, k, lam, extra, lidar,
                     unknown)
    return tight if better(tight, normal) else normal
