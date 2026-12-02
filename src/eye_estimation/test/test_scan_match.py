import math

import numpy as np
import pytest

from eye_estimation.scan_match import match
from eye_sim.sensors import LidarParams, lidar_scan
from eye_sim.world import Box, World

RES = 0.025
BOXES = [Box('a', 1.2, 1.0, 0.5, 0.4), Box('b', 2.8, 2.0, 0.3, 0.6)]


def room(boxes=BOXES, width=4.0, height=3.0):
    """A world and its occupied cells (boxes filled, walls one cell thick, as the sim's grid has them)."""
    world = World(width, height, boxes)
    centres = world.cell_centres(RES)
    occupied = np.zeros(centres.shape[:2], dtype=bool)
    occupied[[0, -1], :] = occupied[:, [0, -1]] = True
    for b in boxes:
        occupied |= world.box_mask(b, centres)
    return world, centres[occupied]


def edge_points(world):
    """Points exactly on the walls and box edges, a cell apart: a map with no rounding to cells."""
    pts = []
    for x0, y0, x1, y1 in world.segments():
        n = max(2, round(math.hypot(x1 - x0, y1 - y0) / RES))
        pts.append(np.array([x0, y0]) + np.linspace(0, 1, n, endpoint=False)[:, None] * [x1 - x0, y1 - y0])
    return np.vstack(pts)


WORLD, MAP = room()


def scan(pose, noise=0.0, world=WORLD, seed=0):
    return lidar_scan(world, np.asarray(pose, dtype=float), LidarParams(noise=noise),
                      np.random.default_rng(seed))


def error(est, truth):
    dth = (est[2] - truth[2] + math.pi) % (2 * math.pi) - math.pi
    return math.hypot(*(est[:2] - truth[:2])), abs(dth)


TRUTHS = [(1.0, 2.0, 0.3), (3.0, 0.8, -2.0), (2.0, 1.5, 1.5), (0.6, 0.6, 3.0)]
OFFSETS = [(0.05, 0.0, math.radians(5)), (-0.035, 0.035, -math.radians(5)),
           (0.0, -0.05, math.radians(5)), (0.035, 0.035, -math.radians(5))]


@pytest.mark.parametrize('noise', [0.0, 0.01])
@pytest.mark.parametrize('truth', TRUTHS)
@pytest.mark.parametrize('offset', OFFSETS)
def test_recovers_the_pose_from_5cm_5deg_off(truth, offset, noise):
    truth = np.array(truth)
    pose, cov, n = match(scan(truth, noise), truth + offset, MAP, RES)
    assert pose is not None and n > 100
    d, dth = error(pose, truth)
    assert d < 0.02 and dth < math.radians(2)


@pytest.mark.parametrize('truth', TRUTHS)
def test_does_not_drift_from_the_true_pose(truth):
    # Not the cell map: rounding edges to cell centres alone puts the optimum 1-1.7 cm from the truth.
    truth = np.array(truth)
    pose, _, _ = match(scan(truth, 0.01), truth, edge_points(WORLD), RES)
    d, dth = error(pose, truth)
    assert d < 0.01 and dth < math.radians(1)


def test_too_few_points_is_rejected():
    ranges = np.full(360, np.inf, dtype=np.float32)
    ranges[:20] = 1.0
    pose, cov, n = match(ranges, (2.0, 1.5, 0.0), MAP, RES)
    assert pose is None and cov is None and n < 30


def test_offset_rotated_laser_returns_axle_pose():
    from eye_estimation.scan_match import scan_points
    axle = np.array([1., 2., 0.3])
    laser = (0.17, -0.08, 0.55)
    c, s = np.cos(axle[2]), np.sin(axle[2])
    sensor = axle + [c * laser[0] - s * laser[1], s * laser[0] + c * laser[1], laser[2]]
    pose, _, _ = match(scan(sensor), axle, edge_points(WORLD), RES, laser=laser)
    assert np.linalg.norm(pose[:2] - axle[:2]) < 0.01
    assert error(pose, axle)[1] < math.radians(1)
    points, _ = scan_points([1., 3.5, 4., np.nan], .1, 0., .1,
                            laser=(.2, .1, np.pi / 2), range_max=3.5)
    assert np.allclose(points, [[.2, 1.1]])


def test_a_scan_from_a_different_room_is_rejected():
    t = 0.1                     # a smaller room whose walls stand clear of every wall and box in the map
    walls = [Box('l', 0.6 - t / 2, 1.5, t, 2.0 + 2 * t), Box('r', 3.4 + t / 2, 1.5, t, 2.0 + 2 * t),
             Box('b', 2.0, 0.5 - t / 2, 2.8, t), Box('t', 2.0, 2.5 + t / 2, 2.8, t)]
    other = World(4.0, 3.0, walls, walls=False)
    pose, _, _ = match(scan((2.0, 1.5, 0.5), 0.01, other), (2.0, 1.5, 0.5), MAP, RES)
    assert pose is None


@pytest.mark.parametrize('noise', [0.0, 0.01])
def test_covariance_is_never_below_one_cell(noise):
    truth = np.array(TRUTHS[2])
    _, cov, _ = match(scan(truth, noise), truth, MAP, RES)
    assert cov[0, 0] >= RES ** 2 and cov[1, 1] >= RES ** 2
    assert cov[2, 2] >= math.radians(1) ** 2
    assert np.count_nonzero(cov - np.diag(np.diag(cov))) == 0
