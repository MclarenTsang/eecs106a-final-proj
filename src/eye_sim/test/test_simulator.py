import math

import numpy as np

from eye_sim.scenarios import SCENARIOS
from eye_sim.sensors import Eye, EyeParams
from eye_sim.simulator import SimConfig, Simulator
from eye_sim.world import World

QUIET = dict(slip_d=0.0, slip_th=0.0, odom_scale_d=0.0, odom_scale_th=0.0,
             odom_noise_d=0.0, odom_noise_th=0.0)


def make(**spec):
    spec = dict(dict(arena=(3.0, 2.0), start=(0.5, 1.0, 0.0)), **spec)
    return Simulator(SimConfig.from_dict(spec), seed=1)


def drive(sim, cmd, seconds):
    return [sim.step(cmd) for _ in range(int(round(seconds / sim.cfg.dt)))]


def test_every_scenario_builds_and_steps():
    for name, spec in SCENARIOS.items():
        sim = Simulator(SimConfig.from_dict(spec))
        assert not sim.world.collides(*sim.cfg.start[:2], sim.cfg.robot.radius), name
        sim.step((0.1, 0.0))


def test_straight_line_distance_without_noise():
    sim = make(robot=QUIET)
    drive(sim, (0.2, 0.0), 5.0)
    # 0.2 m/s for 5 s, minus the 0.2 s ramp at 1 m/s^2
    assert math.isclose(sim.robot.pose[0], 0.5 + 0.2 * 5.0 - 0.5 * 0.2 * 0.2, abs_tol=5e-3)
    assert abs(sim.robot.pose[1] - 1.0) < 1e-9


def test_odometry_starts_at_zero_and_drifts_from_truth():
    sim = make()
    assert np.allclose(sim.robot.odom, 0.0)
    drive(sim, (0.2, 0.3), 8.0)
    moved = sim.robot.pose - np.array(sim.cfg.start)
    assert not np.allclose(sim.robot.odom[:2], moved[:2], atol=1e-3)


def test_base_stops_when_commands_stop_arriving():
    sim = make(robot=QUIET)
    drive(sim, (0.2, 0.0), 1.0)
    before = sim.robot.pose.copy()
    drive(sim, None, 1.5)                        # coasts to a stop after the timeout
    middle = sim.robot.pose.copy()
    drive(sim, None, 1.0)
    assert np.hypot(*(middle - before)[:2]) > 0.05
    assert np.allclose(sim.robot.pose, middle)


def test_robot_does_not_drive_through_a_box():
    sim = make(robot=QUIET, boxes=[dict(name='b', cx=1.2, cy=1.0, w=0.2, h=0.6)])
    drive(sim, (0.2, 0.0), 6.0)
    assert sim.robot.collided
    assert sim.robot.pose[0] < 1.1 - sim.cfg.robot.radius + 1e-6


def test_fixes_arrive_late_and_carry_their_capture_time():
    sim = make(eye=dict(delay=0.2, delay_jitter=0.0, dropout=0.0))
    fixes = [(out.t, f) for out in drive(sim, (0.1, 0.0), 2.0) for f in out.fixes]
    assert len(fixes) > 10
    assert all(arrival - f.stamp >= 0.2 - 1e-9 for arrival, f in fixes)
    assert all(arrival - f.stamp < 0.2 + 2 * sim.cfg.dt for arrival, f in fixes)


def test_blackout_and_out_of_view_give_no_fixes():
    sim = make(eye=dict(dropout=0.0), events=[dict(t=0.0, blackout=10.0)])
    assert not any(out.fixes for out in drive(sim, (0.0, 0.0), 2.0))
    sim = make(eye=dict(dropout=0.0, mode='fixed', facing=-math.pi / 2))   # looking away
    assert not any(out.fixes for out in drive(sim, (0.0, 0.0), 2.0))


def test_auto_head_turns_to_keep_the_robot_in_view():
    sim = make(start=(0.3, 0.5, 0.0), eye=dict(dropout=0.0))
    outs = drive(sim, (0.0, 0.0), 3.0)
    assert sim.eye.in_view(sim.robot.pose[:2])
    assert abs(outs[-1].pan) > math.radians(20)


def test_lower_camera_gives_noisier_fixes():
    world = World(3.0, 2.0)
    rng = np.random.default_rng(0)
    low = Eye(EyeParams(height=0.25), world, rng).fix_covariance((1.5, 1.5))
    high = Eye(EyeParams(height=1.5), world, rng).fix_covariance((1.5, 1.5))
    assert np.trace(low[:2, :2]) > 4 * np.trace(high[:2, :2])


def test_scan_and_grid_shapes():
    sim = make(boxes=[dict(name='b', cx=1.5, cy=1.0, w=0.3, h=0.3)])
    outs = drive(sim, (0.0, 0.0), 2.0)
    scan = next(o.scan for o in outs if o.scan is not None)
    grid = next(o.grid for o in outs if o.grid is not None)
    assert scan.ranges.shape == (360,)
    assert math.isclose(scan.ranges[0], 1.5 - 0.15 - 0.5, abs_tol=0.05)   # box face straight ahead
    assert grid.data.shape == (80, 120)
    assert set(np.unique(grid.data)) <= {-1, 0, 100}
    assert grid.data[40, 60] == 100                                      # centre of the box


def test_same_seed_same_run():
    a = [o.truth for o in drive(make(), (0.15, 0.4), 3.0)]
    b = [o.truth for o in drive(make(), (0.15, 0.4), 3.0)]
    assert np.array_equal(a, b)
