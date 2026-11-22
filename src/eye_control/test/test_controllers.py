import math

import numpy as np
import pytest

from eye_control.controllers import CONTROLLERS, Path
from eye_control.safety import forward_clearance, speed_scale

L_PATH = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]


def simulate(ctrl, pose, steps=4000, dt=0.02, scale=1.0):
    """Ideal unicycle: the command is executed exactly."""
    pose = np.array(pose, dtype=float)
    ref = Path(L_PATH)
    worst = 0.0
    for _ in range(steps):
        v, w, done = ctrl.compute(pose, scale)
        if done:
            return pose, worst, True
        pose += [v * math.cos(pose[2]) * dt, v * math.sin(pose[2]) * dt, w * dt]
        s = ref.project(pose[:2], 0.0, back=10.0, ahead=10.0)
        worst = max(worst, float(np.hypot(*(ref.point(s) - pose[:2]))))
    return pose, worst, False


def test_path_geometry():
    path = Path(L_PATH)
    assert math.isclose(path.length, 2.0)
    assert np.allclose(path.point(1.5), [1.0, 0.5])
    assert np.allclose(path.tangent(1.5), [0.0, 1.0])
    assert math.isclose(path.project(np.array([0.4, 0.2]), 0.0), 0.4)


@pytest.mark.parametrize('name', sorted(CONTROLLERS))
def test_follows_a_corner_and_stops_on_the_goal(name):
    ctrl = CONTROLLERS[name]()
    ctrl.set_path(L_PATH)
    pose, worst, done = simulate(ctrl, (0.0, 0.05, 0.3))
    assert done
    assert np.hypot(pose[0] - 1.0, pose[1] - 1.0) < 0.05
    assert worst < 0.15            # cuts the corner by less than this


@pytest.mark.parametrize('name', sorted(CONTROLLERS))
def test_turns_around_when_facing_the_wrong_way(name):
    ctrl = CONTROLLERS[name]()
    ctrl.set_path(L_PATH)
    _, _, done = simulate(ctrl, (0.0, 0.0, math.pi))
    assert done


@pytest.mark.parametrize('name', sorted(CONTROLLERS))
def test_never_exceeds_limits_and_stops_when_blocked(name):
    ctrl = CONTROLLERS[name]()
    ctrl.set_path(L_PATH)
    for pose in [(0.0, 0.0, 0.0), (0.5, 0.3, 2.0), (1.2, 0.5, -1.0)]:
        v, w, _ = ctrl.compute(np.array(pose), 1.0)
        assert 0.0 <= v <= ctrl.lim.v_max and abs(w) <= ctrl.lim.w_max
        v, _, _ = ctrl.compute(np.array(pose), 0.0)
        assert v == 0.0


@pytest.mark.parametrize('name', sorted(CONTROLLERS))
def test_no_path_means_stop(name):
    ctrl = CONTROLLERS[name]()
    assert tuple(ctrl.compute(np.zeros(3))) == (0.0, 0.0, True)


def test_forward_clearance_only_looks_ahead():
    ranges = np.full(360, np.inf)
    ranges[180] = 0.2              # directly behind
    assert forward_clearance(ranges) == math.inf
    ranges[350] = 0.4              # 10 degrees to the right of straight ahead
    assert math.isclose(forward_clearance(ranges), 0.4)
    ranges[0] = 0.05               # below range_min: not a real return
    assert math.isclose(forward_clearance(ranges), 0.4)


def test_speed_scale_ramp():
    assert speed_scale(0.1) == 0.0
    assert speed_scale(1.0) == 1.0
    assert math.isclose(speed_scale(0.35), 0.5)
    assert speed_scale(math.inf) == 1.0
