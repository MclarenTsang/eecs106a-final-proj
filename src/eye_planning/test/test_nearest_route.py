"""When the goal itself cannot be reached, the planner drives as near to it as it can."""
import math

import numpy as np

from eye_planning.astar import astar, path_blocked, plan
from eye_planning.costmap import FREE, OCCUPIED, Grid, build_cost


def box_grid():
    """2 m x 1 m at 5 cm cells with a 10 cm box in the middle of the floor."""
    data = np.full((20, 40), FREE, dtype=np.int8)
    data[9:11, 19:21] = OCCUPIED
    return Grid(data, 0.05)


def points_cells(grid, points):
    return [grid.to_cell(x, y) for x, y in points]


def test_a_goal_inside_the_keep_out_gets_a_route_to_the_nearest_free_cell():
    grid = box_grid()
    blocked, cost = build_cost(grid, robot_radius=0.1, margin=0.0)
    goal_xy = grid.to_world(21, 10)                       # just beside the box, inside the zone
    goal = grid.to_cell(*goal_xy)
    assert blocked[goal[1], goal[0]]
    cells, points = plan(grid, blocked, cost, grid.to_world(2, 10), goal_xy)
    assert cells is not None and points is not None
    assert not path_blocked(cells, blocked)
    last = grid.to_cell(*points[-1])
    assert not blocked[last[1], last[0]]
    free_y, free_x = np.nonzero(~blocked)
    nearest = min(math.hypot(x - goal[0], y - goal[1]) for x, y in zip(free_x, free_y))
    assert math.hypot(last[0] - goal[0], last[1] - goal[1]) <= nearest + 1.0


def test_the_points_never_touch_a_blocked_cell():
    grid = box_grid()
    blocked, cost = build_cost(grid, robot_radius=0.1, margin=0.0)
    cells, points = plan(grid, blocked, cost, grid.to_world(2, 3), grid.to_world(20, 10))
    assert points is not None
    assert not path_blocked(points_cells(grid, points), blocked)
    assert not path_blocked(cells, blocked)


def test_a_goal_sealed_behind_a_wall_ends_at_the_wall_on_the_goals_side():
    grid = Grid(np.zeros((20, 40), dtype=np.int8), 0.05)
    blocked = np.zeros((20, 40), dtype=bool)
    blocked[:, 20] = True                                 # a full wall, no gap
    cost = np.ones((20, 40))
    start_xy, goal_xy = grid.to_world(3, 10), grid.to_world(35, 10)
    cells, points = plan(grid, blocked, cost, start_xy, goal_xy)
    assert points is not None
    last = grid.to_cell(*points[-1])
    assert last[0] == 19                                  # beside the wall, on the start's side
    assert not blocked[last[1], last[0]]
    goal = grid.to_cell(*goal_xy)
    assert math.dist(last, goal) < math.dist(grid.to_cell(*start_xy), goal)
    assert not path_blocked(cells, blocked)
    assert not path_blocked(points_cells(grid, points), blocked)


def test_the_route_ends_at_the_cell_closest_to_the_goal_not_the_cheapest_one():
    blocked = np.zeros((20, 40), dtype=bool)
    blocked[:, 20] = True
    cells = astar(blocked, np.ones((20, 40)), (3, 2), (35, 17), nearest=True)
    assert cells[-1] == (19, 17)


def test_a_start_that_is_already_as_near_as_it_can_get_gets_no_route():
    grid = Grid(np.zeros((20, 40), dtype=np.int8), 0.05)
    blocked = np.zeros((20, 40), dtype=bool)
    blocked[:, 20] = True
    cost = np.ones((20, 40))
    assert plan(grid, blocked, cost, grid.to_world(19, 10), grid.to_world(35, 10)) == (None, None)
    assert astar(blocked, cost, (19, 10), (35, 10), nearest=True) is None
    # a start beside the wall but further up: still some gain, down the wall
    assert astar(blocked, cost, (19, 2), (35, 10), nearest=True)[-1] == (19, 10)


def test_nearest_false_still_refuses_a_blocked_or_sealed_goal():
    grid = box_grid()
    blocked, cost = build_cost(grid, robot_radius=0.1, margin=0.0)
    start, goal_xy = grid.to_world(2, 10), grid.to_world(21, 10)
    assert plan(grid, blocked, cost, start, goal_xy, nearest=False) == (None, None)
    assert astar(blocked, cost, (2, 10), (21, 10)) is None
    walled = np.zeros((20, 40), dtype=bool)
    walled[:, 20] = True
    assert astar(walled, np.ones((20, 40)), (3, 10), (35, 10)) is None


def test_a_reachable_goal_is_routed_the_same_with_or_without_nearest():
    grid = box_grid()
    blocked, cost = build_cost(grid, robot_radius=0.1, margin=0.0)
    start, goal = grid.to_world(2, 3), grid.to_world(36, 15)
    assert plan(grid, blocked, cost, start, goal) == plan(grid, blocked, cost, start, goal,
                                                          nearest=False)
    cells, points = plan(grid, blocked, cost, start, goal)
    assert points[-1] == goal                             # still joins the exact goal


def test_a_goal_off_the_grid_or_a_start_off_the_grid_gets_no_route():
    grid = box_grid()
    blocked, cost = build_cost(grid, robot_radius=0.1, margin=0.0)
    assert plan(grid, blocked, cost, grid.to_world(2, 3), (5.0, 0.5)) == (None, None)
    assert plan(grid, blocked, cost, (-1.0, 0.5), grid.to_world(36, 15)) == (None, None)
    assert astar(blocked, cost, (2, 3), (99, 3), nearest=True) is None


def test_ties_go_to_the_cheaper_path():
    blocked = np.zeros((5, 9), dtype=bool)
    blocked[2, 5] = True                                  # the goal itself
    cost = np.ones((5, 9))
    cost[2, 4] = 20.0                                     # the four cells beside the goal are
    cost[3, :] = 5.0                                      # all one step off; only (5, 1) is cheap
    cells = astar(blocked, cost, (0, 2), (5, 2), nearest=True)
    assert cells[-1] == (5, 1)


def test_frontier_mode_is_unchanged_for_a_blocked_goal():
    grid = box_grid()
    blocked, cost = build_cost(grid, robot_radius=0.1, margin=0.0)
    unknown = np.zeros(blocked.shape, dtype=bool)
    unknown[:, 30:] = True
    goal_xy = grid.to_world(21, 10)
    assert blocked[10, 21]
    assert plan(grid, blocked, cost, grid.to_world(2, 10), goal_xy, unknown=unknown) == (None, None)
    assert plan(grid, blocked, cost, grid.to_world(2, 10), goal_xy, unknown=unknown,
                nearest=True) == (None, None)
