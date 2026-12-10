"""Grid A*. Pure Python, no ROS.

BASELINE: 8-connected A* over the cost grid from costmap.build_cost().

Then plan() straightens it (shortcut) and spaces the points evenly (resample).

Still to do (workstream D):
  TODO replan trigger tuned on hardware; D* Lite only if A* is too slow.
"""
import heapq
import math
from collections import deque
from itertools import pairwise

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


def reachable(blocked, start):
    """Every cell astar() could get to from `start`, as a bool array [iy, ix]."""
    ny, nx = blocked.shape
    out = np.zeros_like(blocked, dtype=bool)
    out[start[1], start[0]] = True
    queue = deque([start])
    while queue:
        ix, iy = queue.popleft()
        for dx, dy, _ in NEIGHBOURS:
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < nx and 0 <= jy < ny) or blocked[jy, jx] or out[jy, jx]:
                continue
            if dx and dy and (blocked[iy, jx] or blocked[jy, ix]):
                continue
            out[jy, jx] = True
            queue.append((jx, jy))
    return out


def astar(blocked, cost, start, goal, nearest=False):
    """Cheapest path of cells (ix, iy) from start to goal, or None. Indices are [iy, ix].

    With `nearest`, a goal that cannot be reached (it is blocked, or sealed off) gives the path
    to the reachable cell closest to it instead (ties go to the cheaper path), or None when that
    is no closer than where the search started. A goal outside the grid is still None."""
    ny, nx = blocked.shape
    if not (0 <= goal[0] < nx and 0 <= goal[1] < ny):
        return None
    if blocked[goal[1], goal[0]] and not nearest:
        return None
    start = nearest_free(blocked, start)
    if start is None:
        return None

    def heuristic(c):
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)

    def gap(c):
        return (c[0] - goal[0]) ** 2 + (c[1] - goal[1]) ** 2

    def path_to(cell):
        path = [cell]
        while cell in parent:
            cell = parent[cell]
            path.append(cell)
        return path[::-1]

    best = {start: 0.0}
    parent = {}
    closest = (gap(start), 0.0, start)         # (squared distance to the goal, cost, cell)
    frontier = [(heuristic(start), 0.0, start)]
    while frontier:
        _, g, cell = heapq.heappop(frontier)
        if cell == goal:
            return path_to(cell)
        if g > best[cell]:
            continue
        closest = min(closest, (gap(cell), g, cell))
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
    if nearest and closest[0] < gap(start):
        return path_to(closest[2])
    return None


def path_blocked(cells, blocked):
    return any(blocked[iy, ix] for ix, iy in cells)


def replan_due(grid, blocked, points, xy, strikes, ahead=1.0, patience=2):
    """Whether the path `points` (plan()'s second value) needs replanning, and the new `strikes`.

    Replan when a blocked cell lies within `ahead` m of the robot at `xy`, measured along the
    path from its nearest projection, or when the rest of the path has been blocked on `patience`
    updates in a row. A blocked cell further off may be noise or about to be cleared. `strikes` is
    that count: pass back what this returned, and set it to 0 whenever you replan.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) > 1:
        directions = np.diff(pts, axis=0)
        square_lengths = np.sum(directions ** 2, axis=1)
        projections = np.divide(np.sum((xy - pts[:-1]) * directions, axis=1), square_lengths,
                                out=np.zeros_like(square_lengths), where=square_lengths > 0)
        nearest = pts[:-1] + np.clip(projections, 0.0, 1.0)[:, None] * directions
        i = np.argmin(np.sum((nearest - xy) ** 2, axis=1))
        pts = np.vstack((nearest[i], pts[i + 1:]))

    along = 0.0
    for a, b in zip(pts, pts[1:] if len(pts) > 1 else pts):
        length = math.dist(a, b)
        for (ix, iy), entered in segment_cells(grid, a, b):
            if not grid.inside(ix, iy) or blocked[iy, ix]:
                return along + entered * length <= ahead or strikes + 1 >= patience, strikes + 1
        along += length
    return False, 0


def segment_cells(grid, start, end):
    """Cells touched by an arbitrary world segment and their entry fractions along it."""
    x, y = ((float(v) - o) / grid.resolution for v, o in zip(start, grid.origin))
    bx, by = ((float(v) - o) / grid.resolution for v, o in zip(end, grid.origin))
    dx, dy = bx - x, by - y
    events = [0.0, 1.0]
    for a, b in ((x, bx), (y, by)):
        events.extend((edge - a) / (b - a) for edge in range(math.floor(min(a, b)) + 1,
                                                              math.ceil(max(a, b))))
    events.sort()

    def incident(v, direction):
        edge = round(v)
        if abs(v - edge) >= 1e-10:
            return (math.floor(v),)
        return (edge, edge - 1) if direction < 0 else (edge - 1, edge)

    seen = set()
    for t in events:
        for iy in incident(y + t * dy, dy):
            for ix in incident(x + t * dx, dx):
                cell = (ix, iy)
                if cell not in seen:
                    seen.add(cell)
                    yield cell, t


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
    for (ax, ay), (bx, by) in pairwise(cells):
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
    for p, q in pairwise(points):
        n = max(1, round(math.dist(p, q) / spacing))
        out += [(p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n)
                for k in range(1, n)]
        out.append(tuple(q))
    return out


def plan(grid, blocked, cost, start_xy, goal_xy, *, unknown=None, nearest=True):
    """World-coordinate wrapper. Returns (cells, points) or (None, None).

    The exact start and goal are joined to the route where clear. With `nearest` (the default),
    a goal that is occupied or sealed off gets a route to the closest cell the robot can reach,
    unless that is no closer than the start; without it, such a goal yields no route. An
    observed-space route (`unknown` given) never does this: an occupied goal yields no route
    and it may end at a frontier with the exact goal still ahead.
    `cells` are all the cells the smoothed line touches. `points` are SPACING apart.
    """
    start = grid.to_cell(*start_xy)
    goal = grid.to_cell(*goal_xy)
    if not grid.inside(*start) or not grid.inside(*goal):
        return None, None
    if unknown is not None and blocked[goal[1], goal[0]]:
        return None, None
    if unknown is None:
        cells = astar(blocked, cost, start, goal, nearest=nearest)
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

    def clear(a, b):
        return all(grid.inside(ix, iy) and not blocked[iy, ix]
                   for (ix, iy), _ in segment_cells(grid, a, b))

    if cells[0] == start and tuple(start_xy) != points[0]:
        if len(points) > 1 and clear(start_xy, points[1]):
            points[0] = tuple(start_xy)
        elif clear(start_xy, points[0]):
            points.insert(0, tuple(start_xy))
        else:
            return None, None
    if cells[-1] == goal and tuple(goal_xy) != points[-1]:
        if len(points) > 1 and clear(points[-2], goal_xy):
            points[-1] = tuple(goal_xy)
        elif clear(points[-1], goal_xy):
            points.append(tuple(goal_xy))
        else:
            return None, None

    touched = []
    for a, b in zip(points, points[1:] if len(points) > 1 else points):
        for cell, _ in segment_cells(grid, a, b):
            if not touched or cell != touched[-1]:
                touched.append(cell)
    return touched, resample(points, SPACING)


def why_no_route(grid, blocked, start_xy, goal_xy, *, unknown=None):
    """Why plan() gave no route, in plain words, and the closest goal (x, y) the robot can
    reach, or None. Only for the log: plan() makes its own decision.

    During setup "no route" was all we got, and the box, robot and goal had to be moved
    around by guessing. This says which of them is the problem.
    """
    def at(xy):
        return f'({xy[0]:.2f}, {xy[1]:.2f})'

    start, goal = grid.to_cell(*start_xy), grid.to_cell(*goal_xy)
    if not grid.inside(*start):
        return f'the robot at {at(start_xy)} is off the map', None
    if unknown is not None and unknown[start[1], start[0]]:
        return f'Reachy has not seen the floor under the robot at {at(start_xy)} yet', None
    known = blocked if unknown is None else blocked | unknown
    free = nearest_free(known, start)
    if free is None:
        return f'the robot at {at(start_xy)} is boxed in, nothing near it is clear', None

    reach = reachable(known, free)
    iy, ix = np.nonzero(reach)
    best = np.argmin((ix - goal[0]) ** 2 + (iy - goal[1]) ** 2)
    suggestion = tuple(round(v, 2) for v in grid.to_world(int(ix[best]), int(iy[best])))

    ny, nx = blocked.shape
    x0, y0 = grid.origin
    if not grid.inside(*goal):
        reason = (f'the goal {at(goal_xy)} is off the map, which runs x {x0:.2f} to '
                  f'{x0 + nx * grid.resolution:.2f}, y {y0:.2f} to {y0 + ny * grid.resolution:.2f}')
    elif blocked[goal[1], goal[0]]:
        reason = (f'the goal {at(goal_xy)} is too close to a box or the map edge '
                  f'(inside the safety padding)')
    elif unknown is not None and unknown[goal[1], goal[0]]:
        reason = (f'Reachy has not seen the floor at the goal {at(goal_xy)}, and no seen '
                  f'path heads toward it')
    elif reach[goal[1], goal[0]]:
        reason = (f'a route exists, but the robot at {at(start_xy)} cannot get onto it in a '
                  f'straight line, it is probably inside the padding of a box')
    else:
        reason = f'boxes or the map edge cut the robot off from the goal {at(goal_xy)}'
    return reason, suggestion
