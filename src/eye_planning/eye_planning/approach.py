"""Where to stop next to an object: the cheapest reachable spot that faces it.

The mission used to stop APPROACH metres from the object's centre on the line toward the robot.
That point is often inside the planner's blocked zone (robot radius + margin around the object's
footprint, e.g. 0.33 m from the centre of a 30 x 15 cm box along its long side), and A* refuses
a blocked goal, so the robot reported "no route" with a free side in plain view.

choose_approach instead looks along rays out from the object. On each ray it takes the first
cell at least `standoff` from the centre that the robot may stand on, as long as no other
obstacle lies between that cell and the object. It then keeps the candidate with the cheapest
route from the robot on the same costmap the planner uses. Pure numpy, no ROS.
"""
import heapq
import math

import numpy as np

from eye_planning.astar import NEIGHBOURS, nearest_free
from eye_planning.costmap import OCCUPIED, fill_polygon

STANDOFF = 0.30      # m from the object's centre, the mission's APPROACH
MAX_EXTRA = 0.30     # m beyond STANDOFF a candidate may be, for long objects
DIRECTIONS = 36      # rays around the object, every 10 deg


def cost_to_go(blocked, cost, start):
    """Dijkstra from cell `start` over the same moves and prices as astar: {cell: cost}."""
    ny, nx = blocked.shape
    start = nearest_free(blocked, start)
    if start is None:
        return {}
    best = {start: 0.0}
    frontier = [(0.0, start)]
    while frontier:
        g, cell = heapq.heappop(frontier)
        if g > best[cell]:
            continue
        ix, iy = cell
        for dx, dy, step in NEIGHBOURS:
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < nx and 0 <= jy < ny) or blocked[jy, jx]:
                continue
            if dx and dy and (blocked[iy, jx] or blocked[jy, ix]):
                continue
            new_g = g + step * cost[jy, jx]
            if new_g < best.get((jx, jy), math.inf):
                best[(jx, jy)] = new_g
                heapq.heappush(frontier, (new_g, (jx, jy)))
    return best


def choose_approach(grid, blocked, cost, robot_xy, target_xy, footprint=None, *, occupied=None,
                    standoff=STANDOFF, max_extra=MAX_EXTRA, directions=DIRECTIONS):
    """The (x, y) in W to send as the goal, or None if no spot next to the object is reachable.

    grid       costmap.Grid the planner uses (its data says which cells are obstacles)
    blocked    bool [ny, nx], where the robot centre may not go (costmap.build_cost)
    cost       float [ny, nx], the planner's cell prices
    footprint  the object's floor polygon in W, or None for a point object. Its cells do not
               count as "another obstacle in the way".
    occupied   bool [ny, nx] of the obstacles themselves, not inflated, for the line-of-sight
               check. Default: grid.data == OCCUPIED. Pass it when `grid` is a costmap, whose
               100s are the inflated zone. All False skips the check.
    The answer is a cell centre, so the planner sees exactly the cell that was checked.
    """
    start = grid.to_cell(*robot_xy)
    if not grid.inside(*start):
        return None
    reach = cost_to_go(blocked, cost, start)
    if not reach:
        return None
    own = fill_polygon(grid, footprint) if footprint is not None else np.zeros_like(blocked)
    centre = grid.to_cell(*target_xy)
    if grid.inside(*centre):
        own[centre[1], centre[0]] = True
    if occupied is None or np.shape(occupied) != blocked.shape:
        occupied = grid.data == OCCUPIED
    others = np.asarray(occupied, dtype=bool) & ~own
    step = grid.resolution / 2
    best = None
    for k in range(directions):
        a = 2 * math.pi * k / directions
        ux, uy = math.cos(a), math.sin(a)
        r, view_clear = 0.0, True
        while r <= standoff + max_extra and view_clear:
            cell = grid.to_cell(target_xy[0] + r * ux, target_xy[1] + r * uy)
            if not grid.inside(*cell):
                break
            if others[cell[1], cell[0]]:
                view_clear = False                # another obstacle between it and the object
            elif r >= standoff and not blocked[cell[1], cell[0]]:
                if cell in reach and (best is None or reach[cell] < best[0]):
                    best = (reach[cell], cell)
                break                             # the nearest free cell on this ray only
            r += step
    return None if best is None else grid.to_world(*best[1])
