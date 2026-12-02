"""The whole stack against the simulator. A few seconds per run."""
import numpy as np
import pytest

import run_sim
import stack

NAVIGABLE_SCENARIOS = ['floor', 'hidden_box', 'realistic', 'replan', 'occlusion', 'stuck']


def inside(truth, box):
    x0, y0, x1, y1 = box.bounds
    return (truth[:, 0] > x0) & (truth[:, 0] < x1) & (truth[:, 1] > y0) & (truth[:, 1] < y1)


def brief(result):
    return {k: v for k, v in result.items()
            if k not in ('log', 'sim', 'stack', 'path', 'scene', 'recording')}


@pytest.mark.parametrize('scenario', NAVIGABLE_SCENARIOS)
@pytest.mark.parametrize('controller', ['pure_pursuit', 'feedback_lin'])
def test_reaches_the_goal(scenario, controller):
    result = run_sim.run(scenario, controller, seed=0)
    summary = brief(result)
    assert result['success'], summary
    assert result['min_clearance'] > 0.0, summary


@pytest.mark.parametrize('scenario, overrides', [
    ('realistic', {'eye': {'height': 0.75, 'y': -0.6, 'tag_z': 0.10}}),
    ('low_camera', None),
])
def test_persistent_geometric_occlusion_parks_the_robot(scenario, overrides):
    result = run_sim.run(scenario, seed=0, overrides=overrides, timeout=14.0)
    nav, log = result['stack'], result['log']
    assert not result['success'] and not result['collided'], brief(result)
    t, cmd = np.array(log['cmd_t']), np.array(log['cmd'])
    assert (cmd[t < nav.state_fix_stamp, 0] > 0.0).any()
    assert result['time'] - nav.state_fix_stamp > 5.0
    assert (cmd[t >= nav.state_fix_stamp + 4.0] == 0.0).all()
    assert nav.state_stamp > result['time'] - 0.1 and nav.scan_stamp > result['time'] - 0.25


def test_hidden_box_requires_the_lidar_map_for_detection():
    result = run_sim.run('hidden_box', seed=0)
    nav = result['stack']
    box = result['sim'].world.boxes['hidden']
    ix, iy = nav.grid.to_cell(box.cx, box.cy)
    assert result['success'] and nav.replans > 1, brief(result)
    assert nav.memory[iy, ix] == -1 and nav.blocked[iy, ix]
    assert not inside(np.array(nav.points), box).any()


def test_dropped_box_forces_a_new_route():
    """Without the drop, the robot drives through the spot where the box lands."""
    dropped = run_sim.run('replan', seed=0)
    box = dropped['sim'].world.boxes['drop']
    assert dropped['replans'] >= 2
    assert not inside(np.array(dropped['log']['truth']), box).any()

    undisturbed = run_sim.run('replan', seed=0, overrides={'events': []})
    assert undisturbed['success']
    assert inside(np.array(undisturbed['log']['truth']), box).any()


def test_replan_delay_is_the_time_from_the_dropped_box_to_the_next_path():
    dropped = run_sim.run('replan', seed=0)
    (delay,) = dropped['replan_delay']
    assert 0.0 < delay < 3.0, delay                  # the eye's delay and its 2 Hz grid, plus a bit
    assert run_sim.run('floor', seed=0)['replan_delay'] == []
    assert run_sim.replan_delays([dict(t=2.0, move_box=('b', 1, 1))], [1.0, 2.5, 4.0]) == [0.5]
    assert run_sim.replan_delays([dict(t=5.0, move_box=('b', 1, 1))], [1.0, 2.5, 4.0]) == []


@pytest.fixture
def eye_only_costmap(monkeypatch):
    """The costmap without its LiDAR layer, so a box the eye misses surprises the robot."""
    monkeypatch.setattr(stack, 'LidarMap', lambda *args, **kwargs: None)


@pytest.mark.parametrize('controller', ['pure_pursuit', 'feedback_lin'])
@pytest.mark.usefixtures('eye_only_costmap')
def test_stuck_robot_backs_off_and_gets_there(controller):
    """A box the eye misses blocks the route. Without recovery the LiDAR stop parks the robot."""
    result = run_sim.run('stuck', controller, seed=0)
    assert result['success'] and result['recoveries'] >= 1, brief(result)
    parked = run_sim.run('stuck', controller, seed=0, recovery=False, timeout=60.0)
    assert not parked['success'] and not parked['collided'], brief(parked)


@pytest.mark.parametrize('controller', ['pure_pursuit', 'feedback_lin'])
def test_lidar_layer_routes_round_a_box_the_eye_misses(controller):
    """With the LiDAR in the costmap the box is avoided before the LiDAR stop has to act."""
    result = run_sim.run('stuck', controller, seed=0)
    assert result['success'] and result['recoveries'] == 0, brief(result)
    assert result['min_clearance'] > 0.0, brief(result)


@pytest.mark.usefixtures('eye_only_costmap')
def test_commands_stay_inside_the_limits_in_a_full_run():
    result = run_sim.run('stuck', seed=1)
    lim = result['stack'].lim
    cmds = np.array(result['log']['cmd'])
    assert (cmds[:, 0] <= lim.v_max + 1e-9).all() and (cmds[:, 0] >= -lim.v_reverse - 1e-9).all()
    assert (np.abs(cmds[:, 1]) <= lim.w_max + 1e-9).all()
    steps = np.abs(np.diff(cmds, axis=0))
    # Emergency interlocks bypass slew only to command an immediate zero.
    assert ((steps[:, 0] <= lim.a_max * run_sim.CONTROL_PERIOD + 1e-9) | (cmds[1:, 0] == 0)).all()
    assert ((steps[:, 1] <= lim.alpha_max * run_sim.CONTROL_PERIOD + 1e-9) | (cmds[1:, 1] == 0)).all()
    assert (cmds[:, 0] < 0).any()          # it did back up


def test_stack_stops_on_expired_capture_times_and_resumes_with_fresh_data():
    nav = stack.Stack((1.5, 0.75), scan_matching=False)
    pose = (0.45, 0.75, 0.0)
    cov = np.eye(3) * 1e-4
    clear = np.full(360, np.inf)
    nav.on_grid(np.zeros((30, 40), dtype=np.int8), 0.05)
    assert nav.on_fix(pose, cov, 0.0, arrival=0.05)
    assert nav.on_odom(pose, 0.10, arrival=0.15)
    assert nav.on_scan(clear, stamp=0.10, arrival=0.15)
    assert nav.control(0.15)[0] > 0.0

    assert not nav.on_odom(pose, 0.20, arrival=0.80)
    assert not nav.on_scan(clear, stamp=0.20, arrival=0.80)
    assert nav.control(0.80) == (0.0, 0.0)
    assert nav.on_odom(pose, 4.10, arrival=4.11)
    assert nav.on_scan(clear, stamp=4.10, arrival=4.11)
    assert not nav.on_fix(pose, cov, 2.10, arrival=4.11)
    assert nav.control(4.11) == (0.0, 0.0)

    assert nav.on_fix(pose, cov, 4.10, arrival=4.12)
    assert nav.on_odom(pose, 4.13, arrival=4.13)
    assert not nav.on_odom(pose, 4.12, arrival=4.14)
    assert nav.control(4.14)[0] > 0.0


def test_stack_stops_at_observed_frontier_without_claiming_arrival():
    nav = stack.Stack((1.5, 0.75), use_lidar=False, require_lidar_clearance=True)
    data = np.zeros((30, 40), dtype=np.int8)
    data[:, 20:] = -1
    nav.on_grid(data, 0.05)
    cov = np.eye(3) * 1e-4
    start_pose = (0.45, 0.75, 0.0)
    nav.on_fix(start_pose, cov, 0.0)
    nav.on_odom(start_pose, 0.05)
    assert nav.points[-1][0] < 1.0
    x, y = nav.points[-1]
    nav.on_odom((x, y, 0.0), 0.1)
    assert nav.control(0.1) == (0.0, 0.0) and not nav.done
    nav.on_grid(np.zeros_like(data), 0.05)
    assert tuple(nav.points[-1]) == (1.5, 0.75)


@pytest.mark.parametrize('scenario', ['realistic', 'occlusion'])
def test_head_tracker_drives_a_whole_run(scenario):
    """The simulator's eye obeys HeadTracker, which stays 10 degrees off the pan limit."""
    result = run_sim.run(scenario, seed=0, tracker=True)
    assert result['success'], brief(result)
    assert result['sim'].eye.p.mode == 'commanded'
    pan_limit = result['sim'].eye.p.pan_limit
    assert np.abs(result['log']['pan']).max() <= pan_limit - np.radians(10.0) + 1e-9
    assert run_sim.run(scenario, seed=0)['sim'].eye.p.mode == 'auto'


def blackout_error(scan_matching, seed):
    """Largest EKF position error while the eye is blind for 6 s and the odometry is poor."""
    overrides = {'events': [{'t': 6.0, 'blackout': 6.0}],
                 'robot': {'odom_scale_d': 0.03, 'odom_scale_th': 0.05}}
    result = run_sim.run('occlusion', seed=seed, overrides=overrides, scan_matching=scan_matching)
    t, truth, est = (np.array(result['log'][k]) for k in ('t', 'truth', 'est'))
    cmd_t, cmd = (np.array(result['log'][k]) for k in ('cmd_t', 'cmd'))
    blind = (t >= 6.0) & (t <= 12.0)
    assert result['success'], brief(result)
    assert (cmd[(cmd_t >= 10.1) & (cmd_t <= 12.0)] == 0.0).all()
    return np.hypot(*(est[blind, :2] - truth[blind, :2]).T).max()


def test_scan_matching_holds_the_estimate_through_a_blackout():
    seeds = range(3)
    with_matching = np.mean([blackout_error(True, s) for s in seeds])
    without = np.mean([blackout_error(False, s) for s in seeds])
    assert with_matching < without
