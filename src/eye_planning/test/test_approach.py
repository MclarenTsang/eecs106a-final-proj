"""choose_approach: a reachable stopping spot beside an object, on the planner's own costmap."""
import math

import numpy as np
import pytest

from eye_planning.approach import STANDOFF, choose_approach, cost_to_go
from eye_planning.astar import line_cells, plan
from eye_planning.costmap import FREE, OCCUPIED, Grid, build_cost, fill_polygon

RES = 0.025
ARENA = (3.0, 2.0)
ROBOT = (0.4, 1.0)


def rect(cx, cy, w, h):
    return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
            (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]


def world(*boxes):
    """A free arena with these rectangles occupied. Returns (grid, blocked, cost)."""
    data = np.full((int(ARENA[1] / RES), int(ARENA[0] / RES)), FREE, dtype=np.int8)
    grid = Grid(data, RES)
    for box in boxes:
        data[fill_polygon(grid, box)] = OCCUPIED
    blocked, cost = build_cost(grid)
    return grid, blocked, cost


def blocked_at(grid, blocked, xy):
    ix, iy = grid.to_cell(*xy)
    return bool(blocked[iy, ix])


def test_fill_polygon_covers_a_rectangle_and_a_tiny_object():
    grid = Grid(np.zeros((80, 120), dtype=np.int8), RES)
    box = fill_polygon(grid, rect(1.5, 1.0, 0.30, 0.15))
    assert box.sum() * RES * RES == pytest.approx(0.30 * 0.15, rel=0.25)
    assert box[grid.to_cell(1.5, 1.0)[::-1]]
    assert not box[grid.to_cell(1.5, 1.2)[::-1]]
    assert fill_polygon(grid, rect(0.71, 0.33, 0.01, 0.01)).sum() >= 1   # smaller than a cell
    assert not fill_polygon(grid, [(0.0, 0.0), (1.0, 1.0)]).any()        # not a polygon


def test_long_box_gets_a_free_spot_where_the_straight_line_point_is_blocked():
    footprint = rect(1.5, 1.0, 0.30, 0.15)           # box 21, long side across the robot's line
    grid, blocked, cost = world(footprint)
    old = (1.5 - STANDOFF, 1.0)                      # the mission's old approach_point
    assert blocked_at(grid, blocked, old)
    assert plan(grid, blocked, cost, ROBOT, old) == (None, None)

    goal = choose_approach(grid, blocked, cost, ROBOT, (1.5, 1.0), footprint)
    assert goal is not None and not blocked_at(grid, blocked, goal)
    assert math.dist(goal, (1.5, 1.0)) <= STANDOFF + 0.30
    cells, points = plan(grid, blocked, cost, ROBOT, goal)
    assert points and np.allclose(points[-1], goal)
    assert goal[0] < 1.5                             # the side facing the robot, the cheapest


def test_point_object_is_approached_from_the_robot_side_at_the_standoff():
    grid, blocked, cost = world()
    goal = choose_approach(grid, blocked, cost, ROBOT, (2.0, 1.0))
    assert math.dist(goal, (2.0, 1.0)) == pytest.approx(STANDOFF, abs=RES)
    assert goal[0] < 2.0 and abs(goal[1] - 1.0) < 0.1


def test_skips_the_side_hidden_behind_another_box():
    wall = rect(1.6, 1.0, 0.10, 0.80)               # between the robot and the object
    target = rect(2.0, 1.0, 0.10, 0.10)
    grid, blocked, cost = world(wall, target)
    goal = choose_approach(grid, blocked, cost, ROBOT, (2.0, 1.0), target)
    assert goal is not None
    wall_cells = fill_polygon(grid, wall)
    sight = line_cells(grid.to_cell(*goal), grid.to_cell(2.0, 1.0))
    assert not any(wall_cells[iy, ix] for ix, iy in sight)
    assert plan(grid, blocked, cost, ROBOT, goal)[1]


def test_enclosed_object_has_no_approach():
    ring = [rect(2.0, 1.45, 1.0, 0.1), rect(2.0, 0.55, 1.0, 0.1),
            rect(1.55, 1.0, 0.1, 1.0), rect(2.45, 1.0, 0.1, 1.0)]
    grid, blocked, cost = world(*ring)
    assert choose_approach(grid, blocked, cost, ROBOT, (2.0, 1.0)) is None


def test_robot_outside_the_grid_has_no_approach():
    grid, blocked, cost = world()
    assert choose_approach(grid, blocked, cost, (-1.0, 1.0), (2.0, 1.0)) is None


def test_cost_to_go_matches_a_straight_free_run():
    grid, blocked, cost = world()
    reach = cost_to_go(blocked, cost, grid.to_cell(*ROBOT))
    start, end = grid.to_cell(*ROBOT), grid.to_cell(1.4, 1.0)
    assert reach[end] == pytest.approx(end[0] - start[0])
