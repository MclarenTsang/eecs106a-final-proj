import math

import numpy as np

from eye_planning import route as route_module
from eye_planning.costmap import FREE, OCCUPIED, Grid, build_cost
from eye_planning.route import Route, better, plan_route

START, GOAL = (0.3, 0.75), (1.7, 0.75)


def room(gap=None, box=None):
    """2.0 x 1.5 m at 2.5 cm cells. `gap` (m): a wall across x = 1.0 with a gap of that width
    centred on y = 0.75, the only way through. `box` (x, y): a 5 cm obstacle centred there."""
    data = np.full((60, 80), FREE, dtype=np.int8)
    if gap is not None:
        n = round(gap / 0.025)
        low = 30 - n // 2
        data[:, 40] = OCCUPIED
        data[low:low + n, 40] = FREE
    if box is not None:
        ix, iy = round(box[0] / 0.025), round(box[1] / 0.025)
        data[iy - 1:iy + 1, ix - 1:ix + 1] = OCCUPIED
    return Grid(data, 0.025)


def fake(points, margin, shortfall=None):
    """A Route stand-in for better(); shortfall is 0 for a route that reaches the goal."""
    if points is None:
        return Route(None, None, None, None, margin, math.inf)
    return Route([(0, 0)], [(0.0, 0.0)], None, None, margin, 0.0 if shortfall is None else shortfall)


def inside_zone(grid, route):
    cells = [grid.to_cell(*p) for p in route.points]
    return [c for c in cells if route.blocked[c[1], c[0]]]


def test_open_floor_uses_the_normal_margin():
    route = plan_route(room(), START, GOAL)
    assert route.reaches_goal and route.margin == 0.075
    assert route.points[0] == START and route.points[-1] == GOAL


def test_a_narrow_gap_is_taken_at_the_tight_margin():
    grid = room(gap=0.35)
    route = plan_route(grid, START, GOAL)
    assert route.margin == 0.05 and route.reaches_goal
    assert route.shortfall == 0.0
    assert not inside_zone(grid, route)
    # the normal keep-out zone really does close this gap
    normal = plan_route(grid, START, GOAL, tight_margin=0.075)
    assert not normal.reaches_goal


def test_a_gap_that_only_the_tight_margin_passes_works_while_the_goal_is_free_at_the_normal_one():
    grid = room(gap=0.35)
    gx, gy = grid.to_cell(*GOAL)
    normal = plan_route(grid, START, GOAL, tight_margin=0.075)
    assert not normal.blocked[gy, gx]          # the goal itself is fine at the normal margin
    route = plan_route(grid, START, GOAL)
    assert route.reaches_goal and route.margin == 0.05


def test_a_goal_too_close_for_every_margin_keeps_the_normal_short_route():
    """A goal 8 cm from a box face is inside the robot itself (0.105 m): the short route at the
    normal margin is what is wanted."""
    box = (1.5, 0.75)
    goal = (1.5 + 0.025 + 0.08, 0.75)
    grid = room(box=box)
    route = plan_route(grid, START, goal)
    gx, gy = grid.to_cell(*goal)
    assert route.blocked[gy, gx]
    assert route.margin == 0.075 and not route.reaches_goal and route.points is not None
    assert 0.0 < route.shortfall < 0.25


def test_a_goal_5_cm_from_the_robot_front_is_reached_at_the_tight_margin():
    """object_goal_node's goal: robot radius 0.105 + 0.05 from the box face, so 0.155 m plus a
    cell. Inside the normal keep-out zone, outside the tight one."""
    box = (1.5, 0.75)
    goal = (1.5 - 0.025 - 0.175, 0.75)         # on the start side of the box
    grid = room(box=box)
    route = plan_route(grid, START, goal)
    normal = plan_route(grid, START, goal, tight_margin=0.075)
    assert not normal.reaches_goal
    assert route.reaches_goal and route.margin == 0.05


def test_a_goal_2_cm_from_the_robot_front_is_reached_with_the_goal_margin():
    """object_goal_node's goal: 0.105 + 0.02 from the box face, plus a cell. Inside the tight
    zone too, so only the zero margin around the goal reaches it; the rest of the route keeps the
    normal margin."""
    box = (1.5, 0.75)
    goal = (1.5 - 0.025 - 0.15, 0.75)
    grid = room(box=box)
    route = plan_route(grid, START, goal)
    assert route.reaches_goal and route.margin == 0.0
    far = route.blocked.copy()
    normal = plan_route(grid, START, goal, goal_margin=0.075)
    assert not normal.reaches_goal
    gx, gy = grid.to_cell(1.2, 0.75)
    assert far[gy, gx] == normal.blocked[gy, gx]


def test_a_goal_off_the_grid_gets_the_normal_result_without_a_tight_attempt(monkeypatch):
    margins = count_builds(monkeypatch)
    route = plan_route(room(gap=0.35), START, (5.0, 0.75))
    assert margins == [0.075]
    assert route.margin == 0.075 and not route.reaches_goal
    assert route.points is None


def test_a_wide_gap_keeps_the_normal_margin():
    route = plan_route(room(gap=0.45), START, GOAL)
    assert route.margin == 0.075 and route.reaches_goal


def test_a_gap_too_narrow_even_for_the_tight_margin_stops_short():
    route = plan_route(room(gap=0.15), START, GOAL)
    assert not route.reaches_goal
    assert route.points is not None
    assert 0.0 < route.shortfall < math.inf
    assert math.isclose(route.shortfall, math.dist(route.points[-1], GOAL))


def test_a_goal_inside_the_keep_out_zone_ends_short():
    box = (1.5, 0.75)
    goal = (1.5 + 0.025 + 0.08, 0.75)          # 8 cm from the obstacle's edge
    route = plan_route(room(box=box), START, goal)
    assert not route.reaches_goal and route.points is not None
    assert 0.0 < route.shortfall < 0.25


def test_the_blocked_and_cost_grids_belong_to_the_returned_margin():
    grid = room(gap=0.35)
    route = plan_route(grid, START, GOAL)
    blocked, cost = build_cost(grid, 0.105, route.margin, 3.0, 0.08)
    assert np.array_equal(route.blocked, blocked) and np.array_equal(route.cost, cost)


def count_builds(monkeypatch):
    margins = []
    real = route_module.build_cost

    def counting(grid, robot_radius, margin, *args, **kwargs):
        margins.append(margin)
        return real(grid, robot_radius, margin, *args, **kwargs)

    monkeypatch.setattr(route_module, 'build_cost', counting)
    return margins


def test_the_tight_margin_is_tried_only_after_the_normal_one_fails(monkeypatch):
    margins = count_builds(monkeypatch)
    plan_route(room(gap=0.45), START, GOAL)
    assert margins == [0.075]
    margins.clear()
    plan_route(room(gap=0.35), START, GOAL)
    assert margins == [0.075, 0.05]


def test_unknown_space_never_tries_the_tight_margin(monkeypatch):
    margins = count_builds(monkeypatch)
    grid = room(gap=0.35)
    route = plan_route(grid, START, GOAL, unknown=np.zeros(grid.data.shape, dtype=bool))
    assert margins == [0.075]
    assert route.margin == 0.075 and not route.reaches_goal


def test_a_tight_margin_not_below_the_normal_one_makes_a_single_attempt(monkeypatch):
    margins = count_builds(monkeypatch)
    grid = room(gap=0.35)
    route = plan_route(grid, START, GOAL, tight_margin=0.075)
    assert margins == [0.075]
    assert route.margin == 0.075 and not route.reaches_goal
    margins.clear()
    plan_route(grid, START, GOAL, tight_margin=0.2)
    assert margins == [0.075]


def test_better_prefers_any_route_over_none():
    assert better(fake([1], 0.05, 0.5), fake(None, 0.075))
    assert better(fake([1], 0.05, 0.5), None)
    assert not better(fake(None, 0.05), fake([1], 0.075, 0.5))
    assert not better(fake(None, 0.05), fake(None, 0.075))


def test_better_prefers_reaching_the_goal():
    assert better(fake([1], 0.05), fake([1], 0.075, 0.4))
    assert not better(fake([1], 0.075, 0.4), fake([1], 0.05))


def test_better_prefers_the_larger_margin_when_both_reach_the_goal():
    assert better(fake([1], 0.075), fake([1], 0.05))
    assert not better(fake([1], 0.05), fake([1], 0.075))
    assert not better(fake([1], 0.05), fake([1], 0.05))


def test_better_needs_a_real_gain_when_neither_reaches_the_goal():
    assert better(fake([1], 0.05, 0.30), fake([1], 0.075, 0.40))
    assert not better(fake([1], 0.075, 0.40), fake([1], 0.05, 0.30))
    assert not better(fake([1], 0.05, 0.36), fake([1], 0.075, 0.40))    # only 4 cm closer
    assert better(fake([1], 0.05, 0.36), fake([1], 0.075, 0.40), gain=0.03)
