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


# --- E2: command limits, recovery -------------------------------------------------------------

from eye_control.controllers import Limits  # noqa: E402
from eye_control.recovery import BACKING, TRACKING, WAITING, Recovery  # noqa: E402
from eye_control.safety import CommandLimiter, clearance, lidar_points, scan_clearances  # noqa: E402


def test_limiter_never_exceeds_speed_or_acceleration():
    lim = Limits()
    limiter = CommandLimiter(lim)
    rng = np.random.default_rng(0)
    dt = 0.05
    prev = (0.0, 0.0)
    for _ in range(2000):
        v, w = limiter(*rng.uniform(-5.0, 5.0, 2), dt)
        assert -lim.v_reverse - 1e-12 <= v <= lim.v_max + 1e-12
        assert abs(w) <= lim.w_max + 1e-12
        assert abs(v - prev[0]) <= lim.a_max * dt + 1e-12
        assert abs(w - prev[1]) <= lim.alpha_max * dt + 1e-12
        prev = (v, w)


@pytest.mark.parametrize('direction', [-1, 1])
def test_limiter_stops_in_a_blocked_direction_before_allowing_reversal(direction):
    lim = Limits()
    limiter = CommandLimiter(lim)
    dt = 0.05
    for _ in range(5):
        v, w = limiter(direction * 0.08, 0.5, dt)
    assert v == direction * 0.08

    blocked = dict(forward_allowed=direction < 0, reverse_allowed=direction > 0)
    v, w = limiter(-direction * 0.08, 0.7, dt, **blocked)
    assert v == 0.0 and w == pytest.approx(0.7)
    v, w = limiter(-direction * 0.08, 0.7, dt, **blocked)
    assert v == pytest.approx(-direction * lim.a_max * dt)


def test_limiter_reaches_the_command_when_it_can():
    limiter = CommandLimiter(Limits())
    for _ in range(100):
        v, w = limiter(0.1, -0.5, 0.05)
    assert (v, w) == (0.1, -0.5)


def test_clearance_behind_and_with_ros_scan_geometry():
    ranges = np.full(360, np.inf)
    ranges[180] = 0.3
    assert math.isclose(clearance(ranges, math.pi), 0.3)
    # Same scan laid out the way some drivers do it: angle_min = -pi.
    shifted = np.roll(ranges, -180)
    assert math.isclose(clearance(shifted, math.pi, angle_min=-math.pi,
                                  angle_increment=math.radians(1.0)), 0.3)
    assert forward_clearance(shifted, angle_min=-math.pi,
                             angle_increment=math.radians(1.0)) == math.inf


def test_lidar_points_lands_hits_in_the_world():
    ranges = np.full(360, np.inf)
    ranges[0] = 0.5                # straight ahead
    ranges[180] = 0.3              # behind: not sent
    pts = lidar_points(ranges, (1.0, 2.0, math.pi / 2))
    assert np.allclose(pts, [[1.0, 2.5]])


def test_max_range_returns_clear_only_as_far_as_the_sensor_reaches():
    ranges = np.full(360, 0.2)
    assert scan_clearances(ranges, range_max=0.2, stop_distance=0.15) == (math.inf, math.inf)
    assert scan_clearances(ranges, range_max=0.2, stop_distance=0.3) == (None, None)
    assert len(lidar_points(ranges, (0.0, 0.0, 0.0), range_max=0.2)) == 0


def test_recovery_backs_off_then_asks_for_a_new_path():
    rec = Recovery()
    t, pose = 0.0, [1.0, 1.0, 0.0]
    replans = 0
    states = []
    while t < 10.0 and replans == 0:
        cmd, replan = rec.step(t, pose, progress=0.5, scale=0.0)
        if cmd is not None and cmd[0] < 0:
            pose[0] += cmd[0] * 0.05           # back up along -x
        replans += replan
        states.append(rec.state)
        t += 0.05
    assert replans == 1 and rec.count == 1
    assert states.index(BACKING) * 0.05 >= rec.p.stuck_time - 1e-9
    assert math.isclose(1.0 - pose[0], rec.p.back_distance, abs_tol=0.01)
    assert rec.state == WAITING
    rec.new_path()
    assert rec.state == TRACKING
    assert rec.step(t, pose, 0.0, 0.0) == (None, False)


def test_recovery_leaves_a_robot_that_is_getting_somewhere_alone():
    rec = Recovery()
    for i in range(400):                       # 20 s, something ahead, but moving along
        cmd, replan = rec.step(i * 0.05, [0, 0, 0], progress=0.01 * i, scale=0.3)
        assert cmd is None and not replan
    for i in range(400):                       # 20 s stopped with nothing ahead
        cmd, replan = rec.step(20 + i * 0.05, [0, 0, 0], progress=4.0, scale=1.0)
        assert cmd is None and not replan


def test_recovery_does_not_back_into_things():
    rec = Recovery()
    t = 0.0
    while rec.state != BACKING:
        rec.step(t, [0, 0, 0], 0.0, 0.0)
        t += 0.05
    cmd, replan = rec.step(t, [0, 0, 0], 0.0, 0.0, rear_clearance=0.1)
    assert cmd == (0.0, 0.0) and replan


def test_params_yaml_matches_the_code_defaults():
    yaml = pytest.importorskip('yaml')
    import os
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'eye_bringup', 'config', 'params.yaml')
    with open(path) as f:
        params = yaml.safe_load(f)['controller_node']['ros__parameters']
    lim = Limits()
    for key in ('v_max', 'w_max', 'a_max', 'alpha_max', 'v_reverse'):
        assert params[key] == getattr(lim, key), key


def test_recovery_gives_up_waiting_and_tracks_the_old_path_again():
    rec = Recovery()
    t = 0.0
    while rec.state != WAITING:
        rec.step(t, [0, 0, 0], 0.0, 0.0, rear_clearance=0.1)     # nothing behind room: no backing
        t += 0.05
    assert rec.step(t, [0, 0, 0], 0.0, 0.0) == ((0.0, 0.0), False)
    t += rec.p.wait_timeout
    assert rec.step(t, [0, 0, 0], 0.0, 0.0) == (None, False)
    assert rec.state == TRACKING


def test_the_lidar_stop_shrinks_only_near_the_goal_the_route_ends_at():
    from eye_control.safety import stop_distance_for
    goal, end = (1.0, 1.0), np.array([1.0, 1.0])
    assert stop_distance_for((0.2, 1.0), goal, end) == 0.20          # 0.8 m out
    assert stop_distance_for((0.7, 1.0), goal, end) == 0.12          # 0.3 m out
    assert stop_distance_for((0.7, 1.0), goal, np.array([0.8, 1.0])) == 0.20   # route stops short
    assert stop_distance_for(None, goal, end) == 0.20
    assert stop_distance_for((0.7, 1.0), None, None) == 0.20
    from eye_control.safety import near_goal
    assert near_goal((0.7, 1.0), goal, end) and not near_goal((0.2, 1.0), goal, end)
