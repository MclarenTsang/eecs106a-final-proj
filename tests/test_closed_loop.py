"""The whole stack against the simulator. A few seconds per run."""
import numpy as np
import pytest

import run_sim
import stack

SCENARIOS = ['floor', 'realistic', 'replan', 'occlusion', 'low_camera', 'stuck', 'hidden_box']


def inside(truth, box):
    x0, y0, x1, y1 = box.bounds
    return (truth[:, 0] > x0) & (truth[:, 0] < x1) & (truth[:, 1] > y0) & (truth[:, 1] < y1)


def brief(result):
    return {k: v for k, v in result.items()
            if k not in ('log', 'sim', 'stack', 'path', 'scene', 'recording')}


@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('controller', ['pure_pursuit', 'feedback_lin'])
def test_reaches_the_goal(scenario, controller):
    result = run_sim.run(scenario, controller, seed=0)
    summary = brief(result)
    assert result['success'], summary
    assert result['min_clearance'] > 0.0, summary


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
@pytest.mark.parametrize('scenario', ['stuck', 'hidden_box'])
def test_lidar_layer_routes_round_a_box_the_eye_misses(scenario, controller):
    """With the LiDAR in the costmap the box is avoided before the LiDAR stop has to act."""
    result = run_sim.run(scenario, controller, seed=0)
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
    assert (steps[:, 0] <= lim.a_max * run_sim.CONTROL_PERIOD + 1e-9).all()
    assert (steps[:, 1] <= lim.alpha_max * run_sim.CONTROL_PERIOD + 1e-9).all()
    assert (cmds[:, 0] < 0).any()          # it did back up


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
    blind = (t >= 6.0) & (t <= 12.0)
    assert result['success'], brief(result)
    return np.hypot(*(est[blind, :2] - truth[blind, :2]).T).max()


def test_scan_matching_holds_the_estimate_through_a_blackout():
    seeds = range(3)
    with_matching = np.mean([blackout_error(True, s) for s in seeds])
    without = np.mean([blackout_error(False, s) for s in seeds])
    assert with_matching < without
