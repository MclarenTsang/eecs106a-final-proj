"""Grid A*. Pure Python, no ROS.

BASELINE: 8-connected A* over the cost grid from costmap.build_cost().

Still to do (workstream D):
  TODO smooth the path (shortcut + resample) before the controller sees it.
  TODO replan trigger tuned on hardware; D* Lite only if A* is too slow.
"""
import heapq
import math
from collections import deque

SQRT2 = math.sqrt(2.0)
NEIGHBOURS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
              (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]


def nearest_free(blocked, cell, max_steps=400):
    """Closest unblocked cell to `cell` (breadth-first). The robot can end up inside the
    inflated zone, e.g. when a box is dropped next to it."""
    ny, nx = blocked.shape
    seen = {cell}
    queue = deque([cell])
    while queue and len(seen) <= max_steps:
        ix, iy = queue.popleft()
        if 0 <= ix < nx and 0 <= iy < ny and not blocked[iy, ix]:
            return (ix, iy)
        for dx, dy, _ in NEIGHBOURS[:4]:
            nxt = (ix + dx, iy + dy)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return None


def astar(blocked, cost, start, goal):
    """Cheapest path of cells (ix, iy) from start to goal, or None. Indices are [iy, ix]."""
    ny, nx = blocked.shape
    start = nearest_free(blocked, start)
    goal = nearest_free(blocked, goal)
    if start is None or goal is None:
        return None

    def heuristic(c):
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)

    best = {start: 0.0}
    parent = {}
    frontier = [(heuristic(start), 0.0, start)]
    while frontier:
        _, g, cell = heapq.heappop(frontier)
        if cell == goal:
            path = [cell]
            while cell in parent:
                cell = parent[cell]
                path.append(cell)
            return path[::-1]
        if g > best[cell]:
            continue
        ix, iy = cell
        for dx, dy, step in NEIGHBOURS:
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < nx and 0 <= jy < ny) or blocked[jy, jx]:
                continue
            if dx and dy and (blocked[iy, jx] or blocked[jy, ix]):
                continue                       # no squeezing diagonally past a corner
            new_g = g + step * cost[jy, jx]
            if new_g < best.get((jx, jy), math.inf):
                best[(jx, jy)] = new_g
                parent[(jx, jy)] = cell
                heapq.heappush(frontier, (new_g + heuristic((jx, jy)), new_g, (jx, jy)))
    return None


def path_blocked(cells, blocked):
    return any(blocked[iy, ix] for ix, iy in cells)


def plan(grid, blocked, cost, start_xy, goal_xy):
    """World-coordinate wrapper. Returns (cells, points) or (None, None).

    The exact start and goal replace the first and last cell centres, so the
    robot is not asked to shuffle sideways by half a cell.
    """
    start = grid.to_cell(*start_xy)
    goal = grid.to_cell(*goal_xy)
    if not grid.inside(*start) or not grid.inside(*goal):
        return None, None
    cells = astar(blocked, cost, start, goal)
    if cells is None:
        return None, None
    points = [grid.to_world(ix, iy) for ix, iy in cells]
    if cells[0] == start:
        points[0] = tuple(start_xy)
    if cells[-1] == goal:
        points[-1] = tuple(goal_xy)
    return cells, points
