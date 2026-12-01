"""Grid A*. Pure Python, no ROS.

BASELINE: 8-connected A* over the cost grid from costmap.build_cost().

Then plan() straightens it (shortcut) and spaces the points evenly (resample).

Still to do (workstream D):
  TODO replan trigger tuned on hardware; D* Lite only if A* is too slow.
"""
import heapq
import math
from collections import deque

import numpy as np

SQRT2 = math.sqrt(2.0)
SPACING = 0.05                 # m, between the points plan() hands to the controller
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


def replan_due(grid, blocked, points, xy, strikes, ahead=1.0, patience=2):
    """Whether the path `points` (plan()'s second value) needs replanning, and the new `strikes`.

    Replan when a blocked cell lies within `ahead` m of the robot at `xy`, measured along the
    path from its nearest point, or when the rest of the path has been blocked on `patience`
    updates in a row. A blocked cell further off may be noise or about to be cleared. `strikes` is
    that count: pass back what this returned, and set it to 0 whenever you replan.
    """
    pts = np.asarray(points, dtype=float)
    pts = pts[np.argmin(np.hypot(*(pts - xy).T)):]
    along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    cells = [grid.to_cell(*p) for p in pts]
    first = next((a for a, (ix, iy) in zip(along, cells) if blocked[iy, ix]), None)
    if first is None:
        return False, 0
    return first <= ahead or strikes + 1 >= patience, strikes + 1


def line_cells(a, b):
    """Every cell the straight line between the centres of cells a and b touches, in order.

    A line through a shared corner touches all four cells there, so it counts as clipping both
    side cells. This is the same rule as A*'s "no squeezing diagonally past a corner".
    """
    (x, y), (bx, by) = a, b
    nx, ny = abs(bx - x), abs(by - y)
    sx, sy = (bx > x) - (bx < x), (by > y) - (by < y)
    cells = [(x, y)]
    ix = iy = 0
    while ix < nx or iy < ny:
        # Which cell edge does the line cross next? Exact, in integers (0 means a corner).
        side = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx
        if side == 0:
            cells += [(x + sx, y), (x, y + sy)]
            x, y, ix, iy = x + sx, y + sy, ix + 1, iy + 1
        elif side < 0:
            x, ix = x + sx, ix + 1
        else:
            y, iy = y + sy, iy + 1
        cells.append((x, y))
    return cells


def line_clear(blocked, a, b):
    """True if the straight line between the centres of cells a and b touches no blocked cell."""
    return not path_blocked(line_cells(a, b), blocked)


def line_cost(cost, a, b):
    """What driving the straight line between the centres of cells a and b costs, priced like
    A*'s steps: its length times the mean cost of the cells it touches. Pricing it at the dearest
    cell was fine for one flat soft ring but refuses every shortcut near a smooth falloff."""
    cells = line_cells(a, b)
    return math.dist(a, b) * sum(cost[iy, ix] for ix, iy in cells) / len(cells)


def shortcut(cells, blocked, cost):
    """Drop every A* cell that a straight, clear line can skip, unless the line costs more than
    the A* stretch it replaces (it would cut through a costly stretch A* went round). Keeps the
    first and last."""
    # paid[k]: what A* paid to get from cells[0] to cells[k]
    paid = [0.0]
    for (ax, ay), (bx, by) in zip(cells[:-1], cells[1:]):
        paid.append(paid[-1] + math.hypot(bx - ax, by - ay) * cost[by, bx])
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not (line_clear(blocked, cells[i], cells[j]) and
                                 line_cost(cost, cells[i], cells[j]) <= paid[j] - paid[i] + 1e-9):
            j -= 1                         # cells[i + 1] is always reachable: A* stepped there
        out.append(cells[j])
        i = j
    return out


def resample(points, spacing):
    """Points about `spacing` apart along the polyline, keeping every corner and both ends."""
    out = [tuple(points[0])]
    for p, q in zip(points[:-1], points[1:]):
        n = max(1, round(math.dist(p, q) / spacing))
        out += [(p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n)
                for k in range(1, n + 1)]
    return out


def plan(grid, blocked, cost, start_xy, goal_xy, *, unknown=None):
    """World-coordinate wrapper. Returns (cells, points) or (None, None).

    The exact start and goal replace the first and last cell centres, so the
    robot is not asked to shuffle sideways by half a cell.

    `cells` are all the cells the smoothed line touches, so path_blocked() checks what the robot
    will drive. `points` are SPACING apart. The line runs between cell centres, so the exact
    start and goal move it by at most half a cell at its two ends, inside the inflation margin.
    """
    start = grid.to_cell(*start_xy)
    goal = grid.to_cell(*goal_xy)
    if not grid.inside(*start) or not grid.inside(*goal):
        return None, None
    if unknown is None:
        cells = astar(blocked, cost, start, goal)
    else:
        if unknown[start[1], start[0]]:
            return None, None
        known_blocked = blocked | unknown
        cells = None if unknown[goal[1], goal[0]] else astar(known_blocked, cost, start, goal)
        if cells is None:
            # Follow the permissive route only as far as it remains observed.
            route = astar(blocked, cost, start, goal)
            if route is None or known_blocked[route[0][1], route[0][0]]:
                return None, None
            cells = [route[0]]
            for cell in route[1:]:
                if not line_clear(known_blocked, cells[-1], cell):
                    break
                cells.append(cell)
            if len(cells) == 1:
                return None, None
        blocked = known_blocked
    if cells is None:
        return None, None
    corners = shortcut(cells, blocked, cost)
    points = [grid.to_world(ix, iy) for ix, iy in corners]
    if cells[0] == start:
        points[0] = tuple(start_xy)
    if cells[-1] == goal:
        points[-1] = tuple(goal_xy)
    touched = [corners[0]]
    for a, b in zip(corners[:-1], corners[1:]):
        touched += line_cells(a, b)[1:]
    return touched, resample(points, SPACING)
