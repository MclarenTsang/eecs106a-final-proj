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


# --- LidarMap and build_cost(lidar=...) ---------------------------------------------------------

BEAMS = 2 * np.pi / 360
ROOM = (0.5125, 0.5125, 2.4875, 1.4875)    # x0, y0, x1, y1: four walls inside a 3 x 2 m grid
POSE = (1.2, 0.9, 0.4)


def room_scan(pose, room=ROOM):
    """Perfect ranges from `pose` inside an empty rectangular room, one beam per degree.
    Also returns each beam's direction in W."""
    x0, y0, x1, y1 = room
    a = pose[2] + np.arange(360) * BEAMS
    c, s = np.cos(a), np.sin(a)
    with np.errstate(divide='ignore'):
        tx = np.where(c > 0, (x1 - pose[0]) / c, (x0 - pose[0]) / c)
        ty = np.where(s > 0, (y1 - pose[1]) / s, (y0 - pose[1]) / s)
    return np.minimum(tx, ty), c, s


def cell_of(xs, ys, res=0.025):
    return np.floor(ys / res).astype(int), np.floor(xs / res).astype(int)


def test_lidar_scan_marks_the_walls_and_clears_each_ray():
    from eye_planning.costmap import LidarMap
    lidar = LidarMap((80, 120), 0.025)
    ranges, c, s = room_scan(POSE)
    lidar.update(POSE, ranges, BEAMS, 0.12, 3.5)
    walls = cell_of(POSE[0] + ranges * c, POSE[1] + ranges * s)
    assert lidar.occupied()[walls].all()                          # the cell each beam ended in
    assert lidar.occupied().sum() == len(set(zip(*walls)))        # and nothing else
    assert not lidar.free().any()                                 # one pass is not yet "free"
    lidar.update(POSE, ranges, BEAMS, 0.12, 3.5)
    for r in np.arange(0.2, 1.4, 0.1):
        short = r < ranges - 0.1                                  # points on the ray, off the wall
        assert lidar.free()[cell_of(POSE[0] + r * c[short], POSE[1] + r * s[short])].all()
    x0, y0, x1, y1 = ROOM
    beyond = np.ones((80, 120), dtype=bool)
    beyond[int(y0 / 0.025):int(y1 / 0.025) + 1, int(x0 / 0.025):int(x1 / 0.025) + 1] = False
    assert not (lidar.occupied() | lidar.free())[beyond].any()    # behind the walls: still unknown


def test_inf_beams_clear_up_to_range_max_and_mark_nothing():
    from eye_planning.costmap import LidarMap
    res, pose = 0.025, (1.5, 1.0, 0.0)
    lidar = LidarMap((80, 120), res)
    for _ in range(2):
        lidar.update(pose, np.full(360, np.inf), BEAMS, 0.12, 1.0)
    assert not lidar.occupied().any()
    xs, ys = np.meshgrid((np.arange(120) + 0.5) * res, (np.arange(80) + 0.5) * res)
    r = np.hypot(xs - pose[0], ys - pose[1])
    assert lidar.free()[r < 0.97].all()
    assert not lidar.free()[r > 1.03].any()                       # past range_max: unknown
    # Beams that saw nothing along +x clear the wall's place there instead of marking it.
    ranges, _, _ = room_scan(pose)
    ranges[:6] = ranges[-5:] = np.inf
    lidar = LidarMap((80, 120), res)
    for _ in range(2):
        lidar.update(pose, ranges, BEAMS, 0.12, 3.5)
    wall = (int(pose[1] / res), int(ROOM[2] / res))               # the wall at x = 2.4875, y = 1.0
    assert lidar.free()[wall] and not lidar.occupied()[wall]


def test_lidar_ignores_bad_beams_and_a_hit_outlasts_one_miss():
    from eye_planning.costmap import LidarMap
    lidar = LidarMap((80, 120), 0.025)
    ranges = np.full(360, np.nan)
    ranges[10] = 0.05                                             # closer than range_min
    lidar.update(POSE, ranges, BEAMS, 0.12, 3.5)
    assert not (lidar.occupied() | lidar.free()).any()
    ahead = (int(0.9 / 0.025), int(1.9 / 0.025))                  # 0.7 m ahead of (1.2, 0.9, 0)
    for _ in range(3):
        lidar.update((1.2, 0.9, 0.0), np.full(360, 0.7), BEAMS, 0.12, 3.5)
    lidar.update((1.2, 0.9, 0.0), np.full(360, np.inf), BEAMS, 0.12, 3.5)
    assert lidar.occupied()[ahead]


def test_build_cost_without_a_lidar_map_is_what_it_was():
    data = np.zeros((20, 40), dtype=np.int8)
    data[:, 20] = OCCUPIED
    data[10:, 20] = FREE
    data[3:7, 5:15] = UNKNOWN
    grid = Grid(data, 0.05)
    blocked, cost = build_cost(grid)
    same_blocked, same_cost = build_cost(grid, lidar=None)
    assert np.array_equal(blocked, same_blocked) and np.array_equal(cost, same_cost)
    assert blocked.sum() == 388 and cost.sum() == 1468.0          # measured before the LiDAR layer
    assert not blocked[5, 10]                                     # unknown is passable


def test_lidar_hits_block_cells_the_eye_calls_free_or_unknown():
    from eye_planning.costmap import LidarMap
    data = np.full((40, 60), UNKNOWN, dtype=np.int8)
    data[:, :30] = FREE
    data[20, 5] = OCCUPIED
    grid = Grid(data, 0.05)
    lidar = LidarMap(data.shape, 0.05)
    blocked, _ = build_cost(grid, lidar=lidar)
    assert not blocked[30, 50] and not blocked[10, 20]            # unknown stays passable
    pose = (1.5, 1.0, 0.0)
    for _ in range(2):
        lidar.update(pose, np.full(360, np.inf), BEAMS, 0.12, 3.5)
    assert lidar.free()[20, 5]
    blocked, _ = build_cost(grid, lidar=lidar)
    assert blocked[20, 5]                                         # the LiDAR cannot unsee a box
    lidar = LidarMap(data.shape, 0.05)
    lidar.update(pose, np.full(360, 0.3), BEAMS, 0.12, 3.5)       # a ring of hits 0.3 m out
    blocked, _ = build_cost(grid, lidar=lidar)
    assert blocked[int(1.0 / 0.05), int(1.8 / 0.05)] and blocked[int(1.0 / 0.05), 36]
    assert data[20, 36] == UNKNOWN and data[20, 25] == FREE       # one cell unknown, one free


def test_lidar_hits_beside_an_eye_box_are_that_box_and_are_not_added():
    from eye_planning.costmap import LidarMap
    data = np.zeros((40, 60), dtype=np.int8)
    data[18:24, 40:46] = OCCUPIED                                 # the eye's box
    grid = Grid(data, 0.05)
    plain, _ = build_cost(grid)
    lidar = LidarMap(data.shape, 0.05)
    lidar.logodds[21, 38] = 3.0                                   # a hit 1 cell off the box
    blocked, _ = build_cost(grid, lidar=lidar)
    assert np.array_equal(blocked, plain)
    lidar.logodds[21, 30] = 3.0                                   # a hit 10 cells away
    blocked, _ = build_cost(grid, lidar=lidar)
    assert blocked[21, 30] and not np.array_equal(blocked, plain)


def test_lidar_hits_at_the_arena_edge_are_the_wall_and_are_not_added():
    from eye_planning.costmap import LidarMap
    grid = Grid(np.zeros((40, 60), dtype=np.int8), 0.05)
    plain, _ = build_cost(grid)
    lidar = LidarMap(grid.data.shape, 0.05)
    lidar.logodds[1, 30] = lidar.logodds[20, 58] = 3.0            # hits 1 cell inside the edge
    blocked, _ = build_cost(grid, lidar=lidar)
    assert np.array_equal(blocked, plain)                         # the edge is no thicker
    lidar.logodds[4, 30] = 3.0                                    # 4 cells in: not the wall
    blocked, _ = build_cost(grid, lidar=lidar)
    assert blocked[7, 30] and not plain[7, 30]


def test_lidar_forgets_a_hit_that_nothing_sees_again():
    from eye_planning.costmap import LidarMap
    lidar = LidarMap((80, 120), 0.025)
    pose = (1.5, 1.0, 0.0)
    near = np.full(360, np.inf)
    near[:30] = 0.5                                               # a hit ahead
    lidar.update(pose, near, BEAMS, 0.12, 3.5)
    ahead = (int(1.0 / 0.025), int(2.0 / 0.025))
    assert lidar.occupied()[ahead]
    for _ in range(60):                                           # then no beam reaches that cell
        lidar.update(pose, np.full(360, np.nan), BEAMS, 0.12, 3.5)
    assert not lidar.occupied()[ahead]
