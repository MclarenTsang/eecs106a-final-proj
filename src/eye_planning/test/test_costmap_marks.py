"""LiDAR confirmation (one hit is not an obstacle) and marks that fade."""
import math

import numpy as np

from eye_planning.costmap import (CLAMP, FREE, OCCUPIED_ABOVE, Grid, LidarMap, build_cost, mark,
                                  marked)

BEAMS = 2 * np.pi / 360
POSE = (1.5, 1.0, 0.0)


def ahead_hit():
    """A scan with one beam ending 0.5 m ahead of POSE, the rest seeing nothing."""
    ranges = np.full(360, np.inf)
    ranges[0] = 0.5
    return ranges


AHEAD = (int(1.0 / 0.025), int(2.0 / 0.025))


def test_one_hit_from_unknown_is_not_occupied_and_two_in_a_row_are():
    lidar = LidarMap((80, 120), 0.025)
    lidar.update(POSE, ahead_hit(), BEAMS, 0.12, 3.5)
    assert lidar.logodds[AHEAD] > 0 and not lidar.occupied()[AHEAD]
    lidar.update(POSE, ahead_hit(), BEAMS, 0.12, 3.5)
    assert lidar.occupied()[AHEAD]


def test_a_hit_in_one_scan_is_gone_before_the_next_one_that_sees_it_can_count():
    lidar = LidarMap((80, 120), 0.025)
    lidar.update(POSE, ahead_hit(), BEAMS, 0.12, 3.5)
    for _ in range(30):                                  # beams that miss the cell: only decay
        lidar.update(POSE, np.full(360, np.nan), BEAMS, 0.12, 3.5)
    lidar.update(POSE, ahead_hit(), BEAMS, 0.12, 3.5)
    assert not lidar.occupied()[AHEAD]


def test_two_hits_fade_when_nothing_sees_the_cell_again_after_11_scans():
    lidar = LidarMap((80, 120), 0.025)
    for _ in range(2):
        lidar.update(POSE, ahead_hit(), BEAMS, 0.12, 3.5)
    nothing = np.full(360, np.nan)
    for _ in range(10):
        lidar.update(POSE, nothing, BEAMS, 0.12, 3.5)
    assert lidar.occupied()[AHEAD]                       # 1.18 * 0.97 ** 10 = 0.87: still there
    lidar.update(POSE, nothing, BEAMS, 0.12, 3.5)
    assert not lidar.occupied()[AHEAD]                   # 0.85: gone after 11 scans


def test_a_cell_clamped_free_needs_7_hits_in_a_row_and_a_saturated_one_5_passes_to_clear():
    lidar = LidarMap((80, 120), 0.025)
    lidar.logodds[AHEAD] = -CLAMP
    for n in range(1, 8):
        lidar.update(POSE, ahead_hit(), BEAMS, 0.12, 3.5)
        assert lidar.occupied()[AHEAD] == (n == 7)       # 6 hits reach 0.84, just short
    lidar.logodds[AHEAD] = CLAMP
    for n in range(1, 9):
        lidar.update(POSE, np.full(360, np.inf), BEAMS, 0.12, 3.5)
        assert lidar.occupied()[AHEAD] == (n < 5)
        assert lidar.free()[AHEAD] == (n >= 8)
    assert OCCUPIED_ABOVE > 0.84


def test_marks_start_at_minus_infinity_and_keep_the_stamp():
    grid = Grid(np.zeros((40, 40), dtype=np.int8), 0.05)
    marks = mark(None, grid, [(1.01, 1.01), (50.0, 50.0), (-1.0, 0.5)], stamp=12.5)
    assert marks.shape == (40, 40) and marks.dtype == float
    assert marks[20, 20] == 12.5 and np.isfinite(marks).sum() == 1
    assert np.isneginf(marks[0, 0])
    assert mark(np.zeros((3, 3)), grid, [(1.01, 1.01)]).shape == (40, 40)   # wrong shape: new
    assert mark(None, grid, [(1.01, 1.01)])[20, 20] == 0.0                    # stamp defaults to 0


def test_a_mark_blocks_while_fresh_and_not_after_its_lifetime():
    grid = Grid(np.zeros((40, 40), dtype=np.int8), 0.05)
    marks = mark(None, grid, [(1.01, 1.01)], stamp=100.0)
    assert marked(marks, 100.0, 30.0)[20, 20]
    assert marked(marks, 130.0, 30.0)[20, 20]            # exactly the lifetime: still counts
    assert not marked(marks, 130.1, 30.0)[20, 20]
    assert marked(marks, 130.0, 30.0).sum() == 1         # never-marked cells are not marked


def test_marking_a_cell_again_refreshes_it_and_leaves_the_others():
    grid = Grid(np.zeros((40, 40), dtype=np.int8), 0.05)
    marks = mark(None, grid, [(1.01, 1.01), (0.51, 0.51)], stamp=0.0)
    marks = mark(marks, grid, [(1.01, 1.01)], stamp=50.0)
    now = 60.0
    mask = marked(marks, now, 30.0)
    assert mask[20, 20] and not mask[10, 10]             # refreshed vs. 60 s old


def test_an_infinite_lifetime_keeps_every_mark_and_no_marks_is_none():
    grid = Grid(np.zeros((40, 40), dtype=np.int8), 0.05)
    marks = mark(None, grid, [(1.01, 1.01), (0.51, 0.51)], stamp=0.0)
    mask = marked(marks, 1e9)
    assert mask.sum() == 2 and mask[20, 20] and mask[10, 10]
    assert marked(None, 5.0, 30.0) is None
    assert marked(None, 5.0) is None


def test_build_cost_blocks_a_fresh_mark_and_ignores_a_faded_one():
    grid = Grid(np.full((40, 40), FREE, dtype=np.int8), 0.05)
    marks = mark(None, grid, [(1.01, 1.01)], stamp=10.0)
    blocked, _ = build_cost(grid, extra=marked(marks, 20.0, 30.0))
    assert blocked[20, 20] and blocked[20, 23] and not blocked[20, 30]
    plain, _ = build_cost(grid)
    faded, _ = build_cost(grid, extra=marked(marks, 100.0, 30.0))
    assert not plain[20, 20] and np.array_equal(faded, plain)
    none, _ = build_cost(grid, extra=marked(None, 20.0, 30.0))
    assert np.array_equal(none, plain)


def test_hit_constants_match_the_comment():
    from eye_planning.costmap import DECAY, HIT
    assert HIT <= OCCUPIED_ABOVE < HIT * DECAY + HIT
    assert math.isclose(HIT * DECAY + HIT, 1.182)
