import numpy as np

from eye_planning.astar import astar, path_blocked, plan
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
