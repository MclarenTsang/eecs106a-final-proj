"""tagged_box_grid: box poses in, occupancy grid out (B3)."""
import math

import numpy as np
import pytest

from eye_perception.obstacle_detector import tagged_box_grid
from eye_perception.tag_localizer import make_T, rot_z

ARENA = (2.0, 1.5)
RES = 0.025
BOXES = {20: {'w': 0.30, 'h': 0.15, 'height': 0.2}}


def pose(x, y, yaw_deg):
    return make_T(rot_z(math.radians(yaw_deg)), [x, y, 0.0])


def inside(shape, T, w, h):
    """Cells whose centre is inside the w x h rectangle at T (the box's own axes are T's columns)."""
    ny, nx = shape
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * RES, (np.arange(ny) + 0.5) * RES)
    dx, dy = X - T[0, 3], Y - T[1, 3]
    u = T[0, 0] * dx + T[1, 0] * dy
    v = T[0, 1] * dx + T[1, 1] * dy
    return (np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)


@pytest.mark.parametrize('yaw', [0, 30, 90, -135])
def test_footprint_is_100_within_one_cell_and_0_elsewhere(yaw):
    T = pose(1.1, 0.7, yaw)
    grid = tagged_box_grid({20: T}, BOXES, ARENA, RES)
    assert grid.dtype == np.int8 and grid.shape == (60, 80)
    w, h = BOXES[20]['w'], BOXES[20]['h']
    assert np.all(grid[inside(grid.shape, T, w - 2 * RES, h - 2 * RES)] == 100)   # a cell in from the edge
    assert np.all(grid[~inside(grid.shape, T, w + 2 * RES, h + 2 * RES)] == 0)    # a cell out from it
    assert set(np.unique(grid)) == {0, 100}
    assert (grid == 100).sum() * RES ** 2 == pytest.approx(w * h, rel=0.1)


def test_yaw_90_swaps_the_sides():
    grid = tagged_box_grid({20: pose(1.0, 0.75, 90)}, BOXES, ARENA, RES)
    ys, xs = np.nonzero(grid == 100)
    assert (xs.max() - xs.min() + 1) * RES == pytest.approx(0.15, abs=RES)
    assert (ys.max() - ys.min() + 1) * RES == pytest.approx(0.30, abs=RES)


def test_a_tipped_pose_gives_the_same_footprint():
    c, s = math.cos(0.2), math.sin(0.2)
    tipped = pose(1.1, 0.7, 30)
    tipped[:3, :3] = tipped[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])   # 0.2 rad about x
    assert np.array_equal(tagged_box_grid({20: tipped}, BOXES, ARENA, RES),
                          tagged_box_grid({20: pose(1.1, 0.7, 30)}, BOXES, ARENA, RES))


def test_seen_mask_leaves_the_rest_unknown():
    seen = np.zeros((60, 80), dtype=bool)
    seen[:, :40] = True                                    # the left half of the arena is in view
    grid = tagged_box_grid({20: pose(0.5, 0.7, 0)}, BOXES, ARENA, RES, seen=seen)
    box = inside(grid.shape, pose(0.5, 0.7, 0), 0.30, 0.15)
    assert np.all(grid[box] == 100)
    assert np.all(grid[:, :40][~box[:, :40]] == 0)
    assert np.all(grid[:, 40:] == -1)


def test_a_box_partly_outside_the_arena_is_clipped():
    T = pose(0.05, 1.45, 30)                               # corner of the arena: most of it is outside
    grid = tagged_box_grid({20: T}, BOXES, ARENA, RES)
    assert grid.shape == (60, 80)
    blocked = (grid == 100).sum()
    assert 0 < blocked < 0.30 * 0.15 / RES ** 2
    assert np.all(grid[:, 40:] == 0) and np.all(grid[:30] == 0)       # nothing wrapped to the far side
    assert np.all(tagged_box_grid({20: pose(5.0, 5.0, 0)}, BOXES, ARENA, RES) == 0)   # wholly outside


def test_no_boxes_is_an_all_free_grid():
    grid = tagged_box_grid({}, BOXES, ARENA, RES)
    assert grid.shape == (60, 80) and np.all(grid == 0)
    assert np.all(tagged_box_grid({}, BOXES, ARENA, RES, seen=np.zeros((60, 80), bool)) == -1)
