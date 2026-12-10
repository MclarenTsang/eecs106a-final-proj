"""Route choice by clearance. Pure Python, no ROS.

plan_route() tries the normal clearance first. If that does not reach the goal it tries a tight
one (the robot is 0.21 m wide, so gaps the normal clearance closes are often drivable), and keeps
whichever route is better. When the goal itself lies in the normal keep-out zone, the tight route
is kept only if it reaches the goal. If neither reaches it, a last try uses `goal_margin` (0) but
only within `goal_area` metres of the goal, the normal zone everywhere else: object_goal_node puts
the robot's front 2 cm from the object it was sent to, inside both zones. The controller lets the
LiDAR stop shrink near the goal for it. If no route reaches the goal, plan() has already stopped at the
reachable cell nearest it, and that is the route returned.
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


def _goal_attempt(grid, margin, goal_margin, goal_area, start_xy, goal_xy, robot_radius, k, lam,
                  extra, lidar, unknown):
    """The normal zone, but `goal_margin` within `goal_area` m of the goal."""
    blocked, cost = build_cost(grid, robot_radius, margin, k, lam, extra=extra, lidar=lidar)
    near_blocked, near_cost = build_cost(grid, robot_radius, goal_margin, k, lam, extra=extra,
                                         lidar=lidar)
    rows, cols = np.indices(blocked.shape)
    xs = grid.origin[0] + (cols + 0.5) * grid.resolution
    ys = grid.origin[1] + (rows + 0.5) * grid.resolution
    near = np.hypot(xs - goal_xy[0], ys - goal_xy[1]) <= goal_area
    blocked = np.where(near, near_blocked, blocked)
    cost = np.where(near, near_cost, cost)
    cells, points = plan(grid, blocked, cost, start_xy, goal_xy, unknown=unknown)
    shortfall = math.inf if points is None else math.dist(points[-1], goal_xy)
    return Route(cells, points, blocked, cost, goal_margin, shortfall)


def plan_route(grid, start_xy, goal_xy, *, robot_radius=0.105, margin=0.075, tight_margin=0.05,
               k=3.0, lam=0.08, extra=None, lidar=None, unknown=None, goal_margin=0.0,
               goal_area=0.3):
    """Route to `goal_xy` at the normal margin, else at `tight_margin`, else as near as possible.

    For a goal in the normal keep-out zone the tight route is used only if it reaches the goal,
    and then the goal-area route (see the module docstring), also only if it reaches it.
    The tight margin is not tried for a goal off the grid, nor when `unknown` is given: a route
    through a gap nobody has seen in full is not worth squeezing.
    """
    normal = _attempt(grid, margin, start_xy, goal_xy, robot_radius, k, lam, extra, lidar, unknown)
    if normal.reaches_goal or not tight_margin < margin or unknown is not None:
        return normal
    ix, iy = grid.to_cell(*goal_xy)
    if not grid.inside(ix, iy):
        return normal
    tight = _attempt(grid, tight_margin, start_xy, goal_xy, robot_radius, k, lam, extra, lidar,
                     unknown)
    if not normal.blocked[iy, ix]:
        return tight if better(tight, normal) else normal
    if tight.reaches_goal:
        return tight
    if goal_margin < tight_margin:
        close = _goal_attempt(grid, margin, goal_margin, goal_area, start_xy, goal_xy,
                              robot_radius, k, lam, extra, lidar, unknown)
        if close.reaches_goal:
            return close
    return normal
