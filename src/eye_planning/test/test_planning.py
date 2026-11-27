import numpy as np

from eye_planning.astar import (astar, line_cells, line_clear, path_blocked, plan, resample,
                                shortcut)
from eye_planning.costmap import FREE, OCCUPIED, UNKNOWN, Grid, build_cost, inflate, remember


def wall_grid(gap=True):
    """2 m x 1 m at 5 cm cells with a wall across the middle, optionally with a gap at the top."""
    data = np.full((20, 40), FREE, dtype=np.int8)
    data[:, 20] = OCCUPIED
    if gap:
        data[10:, 20] = FREE
    return Grid(data, 0.05)


def test_grid_cell_conversions_round_trip():
    grid = Grid(np.zeros((20, 40), dtype=np.int8), 0.05, origin=(1.0, -1.0))
    assert grid.to_cell(1.26, -0.99) == (5, 0)
    assert np.allclose(grid.to_world(5, 0), (1.275, -0.975))
    assert grid.inside(39, 19) and not grid.inside(40, 0)


def test_inflate_grows_by_a_disc_and_blocks_the_border():
    mask = np.zeros((11, 11), dtype=bool)
    mask[5, 5] = True
    grown = inflate(mask, 2, border=False)
    assert grown[5, 7] and grown[3, 5] and not grown[3, 3] and not grown[5, 8]
    assert inflate(np.zeros((11, 11), dtype=bool), 1)[0].all()


def test_remember_keeps_last_known_value():
    old = np.array([[FREE, OCCUPIED, UNKNOWN]], dtype=np.int8)
    new = np.array([[UNKNOWN, FREE, UNKNOWN]], dtype=np.int8)
    assert remember(old, new).tolist() == [[FREE, FREE, UNKNOWN]]
    assert remember(None, new) is not new


def test_astar_goes_through_the_gap_and_never_through_blocked_cells():
    grid = wall_grid()
    blocked, cost = build_cost(grid, robot_radius=0.05, margin=0.0)
    cells, points = plan(grid, blocked, cost, (0.5, 0.25), (1.5, 0.25))
    assert cells is not None
    assert not path_blocked(cells, blocked)
    assert max(iy for _, iy in cells) >= 10               # had to climb to the gap
    assert points[0] == (0.5, 0.25) and points[-1] == (1.5, 0.25)
    steps = np.abs(np.diff(np.array(cells), axis=0))
    assert steps.max() == 1                               # 8-connected, no jumps


def test_astar_returns_none_when_sealed():
    grid = wall_grid(gap=False)
    blocked, cost = build_cost(grid, robot_radius=0.05, margin=0.0)
    assert plan(grid, blocked, cost, (0.5, 0.25), (1.5, 0.25)) == (None, None)


def test_astar_prefers_known_free_cells_over_unknown():
    data = np.full((9, 9), FREE, dtype=np.int8)
    data[2:7, 2:7] = UNKNOWN
    cost = np.where(data == UNKNOWN, 5.0, 1.0)
    path = astar(np.zeros((9, 9), dtype=bool), cost, (0, 4), (8, 4))
    assert all(data[iy, ix] == FREE for ix, iy in path)


def test_marks_block_cells_that_the_eye_shows_free():
    from eye_planning.costmap import Grid, build_cost, mark
    grid = Grid(np.zeros((40, 40), dtype=np.int8), 0.05)
    marks = mark(None, grid, [(1.01, 1.01), (50.0, 50.0)])       # second one is off the grid
    assert marks.sum() == 1 and marks[20, 20]
    blocked, _ = build_cost(grid, extra=marks)
    assert blocked[20, 20] and blocked[20, 23] and not blocked[20, 30]
    plain, _ = build_cost(grid)
    assert not plain[20, 20]


def turns(points, tol=1e-3):
    """How many times a polyline changes direction."""
    d = np.diff(np.asarray(points, dtype=float), axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    return int((np.abs(np.angle(np.exp(1j * np.diff(heading)))) > tol).sum())


def along(points, step=0.01):
    """Cells of points spaced `step` along the polyline, to compare with what plan() returns."""
    pts = np.asarray(points, dtype=float)
    out = []
    for p, q in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(*(q - p)) / step))
        out += [p + (q - p) * k / n for k in range(n + 1)]
    return [(int(x // 0.05), int(y // 0.05)) for x, y in out]


def test_line_clear_is_conservative_about_corners():
    blocked = np.zeros((5, 5), dtype=bool)
    blocked[2, 3] = True
    assert not line_clear(blocked, (0, 0), (4, 4))        # a corner of the blocked cell touches it
    assert not line_clear(blocked, (0, 2), (4, 2))        # straight through it
    assert line_clear(blocked, (0, 0), (4, 1))
    assert line_clear(blocked, (3, 3), (3, 3))
    diagonal = np.zeros((5, 5), dtype=bool)
    diagonal[1, 2] = True                                 # one side cell of a diagonal step
    assert not line_clear(diagonal, (1, 1), (2, 2))


def test_shortcut_keeps_corners_that_are_needed_and_drops_the_rest():
    blocked = np.zeros((6, 6), dtype=bool)
    cost = np.ones((6, 6))
    staircase = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 3)]
    assert shortcut(staircase, blocked, cost) == [(0, 0), (5, 3)]
    blocked[1:, 3] = True                                 # a wall with a gap at the bottom row
    raw = [(0, 5), (1, 4), (2, 3), (2, 2), (2, 1), (2, 0), (3, 0), (4, 0)]
    corners = shortcut(raw, blocked, cost)
    assert corners[0] == (0, 5) and corners[-1] == (4, 0) and len(corners) > 2


def test_shortcut_does_not_cut_through_a_soft_cost_band_the_path_went_round():
    blocked = np.zeros((12, 12), dtype=bool)
    cost = np.ones((12, 12))
    cost[3:9, 5:7] = 3.0                                  # a soft band, 2 cells wide, rows 3 to 8
    start, goal = (0, 6), (11, 6)
    raw = astar(blocked, cost, start, goal)
    assert not any(cost[iy, ix] > 1 for ix, iy in raw)    # A* went round the band
    corners = shortcut(raw, blocked, cost)
    assert len(corners) > 2
    assert not any(cost[iy, ix] > 1 for ix, iy in sum((line_cells(a, b) for a, b in
                                                       zip(corners[:-1], corners[1:])), []))
    # With the band gone the same two ends are joined by a single straight line.
    flat = np.ones((12, 12))
    assert shortcut(astar(blocked, flat, start, goal), blocked, flat) == [start, goal]


def test_resample_spaces_points_and_keeps_corners():
    pts = resample([(0.0, 0.0), (0.5, 0.0), (0.5, 0.2)], 0.05)
    assert pts[0] == (0.0, 0.0) and pts[-1] == (0.5, 0.2)
    assert any(np.allclose(p, (0.5, 0.0)) for p in pts)
    gaps = np.hypot(*np.diff(np.array(pts), axis=0).T)
    assert 0.03 < gaps.min() and gaps.max() < 0.07


def test_smoothed_path_never_crosses_a_blocked_cell_and_has_fewer_corners():
    grid = wall_grid()
    blocked, cost = build_cost(grid, robot_radius=0.05, margin=0.0)
    start, goal = grid.to_world(10, 5), grid.to_world(30, 5)  # cell centres, so the line is exact
    cells, points = plan(grid, blocked, cost, start, goal)
    assert not path_blocked(along(points), blocked)
    assert points[0] == start and points[-1] == goal
    raw = astar(blocked, cost, grid.to_cell(*start), grid.to_cell(*goal))
    raw_turns = turns([grid.to_world(ix, iy) for ix, iy in raw])
    assert raw_turns > turns(points) >= 1
    assert turns(points) <= 3                             # up to the gap, through it, down again
    gaps = np.hypot(*np.diff(np.array(points), axis=0).T)
    assert gaps.max() <= 0.075


def test_returned_cells_cover_the_line_the_robot_drives():
    grid = wall_grid()
    blocked, cost = build_cost(grid, robot_radius=0.05, margin=0.0)
    cells, points = plan(grid, blocked, cost, grid.to_world(10, 5), grid.to_world(30, 5))
    assert set(along(points)) <= set(cells)
    steps = np.abs(np.diff(np.array(cells), axis=0))
    assert steps.max() == 1                               # still a connected chain of cells
    assert not path_blocked(cells, blocked)
