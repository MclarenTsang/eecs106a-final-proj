"""The whole stack against the simulator. A few seconds per run."""
import functools

import numpy as np
import pytest

import run_sim
import stack

NAVIGABLE_SCENARIOS = ['floor', 'hidden_box', 'realistic', 'replan', 'occlusion', 'stuck', 'crowded']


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


def test_crowded_route_squeezes_through_the_tight_gap(monkeypatch):
    """The 0.34 m gap is too narrow for the normal clearance (0.36 m), so the route through it is
    a tight one; once the robot is past the gap a wider route takes over."""
    margins = []
    adopt = stack.Stack._adopt
    monkeypatch.setattr(stack.Stack, '_adopt',
                        lambda self, route: (margins.append(route.margin), adopt(self, route))[1])
    result = run_sim.run('crowded', seed=0)
    assert result['success'] and result['min_clearance'] > 0.0, brief(result)
    assert 0.05 in margins and margins[-1] == 0.075, margins


def test_crowded_has_no_way_through_without_the_tight_clearance(monkeypatch):
    monkeypatch.setattr(run_sim, 'Stack', functools.partial(stack.Stack, tight_margin=0.075))
    result = run_sim.run('crowded', seed=0, timeout=40.0)
    assert not result['success'] and not result['collided'], brief(result)
    assert not result['stack'].route.reaches_goal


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


def ready_stack(data, goal=(1.5, 0.75), **kwargs):
    """A Stack that has a pose at (0.45, 0.75) and has seen `data`, a 30 x 40 grid of 0.05 m cells."""
    nav = stack.Stack(goal, use_lidar=False, scan_matching=False, **kwargs)
    nav.on_grid(data, 0.05)
    pose = (0.45, 0.75, 0.0)
    nav.on_fix(pose, np.eye(3) * 1e-4, 0.0)
    nav.on_odom(pose, 0.05)
    return nav


def wall_at(x, free=False):
    """Occupied from x (m) to the far edge of the grid, over its full height, unless `free`."""
    data = np.zeros((30, 40), dtype=np.int8)
    if not free:
        data[:, int(round(x / 0.05)):] = 100
    return data


def test_obstacle_near_the_goal_ends_the_route_short_and_a_full_route_follows_when_it_goes():
    """0.15 m is inside the normal clearance (0.18 m). The tight tier is for gaps only, so the
    route is the short one at the normal margin, never a squeeze toward the obstacle."""
    goal = (1.52, 0.75)
    nav = ready_stack(wall_at(1.65), goal=goal)
    assert nav.route.margin == 0.075 and not nav.route.reaches_goal, nav.route.margin
    assert tuple(nav.points[-1]) != goal
    assert nav.ctrl.path is not None                         # it drives as near as it can get
    replans = nav.replans

    nav.on_odom((0.45, 0.75, 0.0), 0.2)                      # too soon to look again
    nav.on_grid(wall_at(1.65, free=True), 0.05)
    assert not nav.route.reaches_goal and nav.replans == replans

    nav.on_odom((0.45, 0.75, 0.0), 0.7)                      # the odometry alone finds it
    assert nav.route.reaches_goal and nav.route.margin == 0.075
    assert tuple(nav.points[-1]) == goal
    assert nav.replans == replans + 1


def test_obstacle_close_to_the_goal_stops_the_route_short_until_it_goes():
    nav = ready_stack(wall_at(1.6))                          # 0.10 m from the goal
    assert nav.route is not None and nav.route.points is not None
    assert not nav.route.reaches_goal and nav.route.shortfall > 0.05
    assert nav.route.margin == 0.075
    assert tuple(nav.points[-1]) != (1.5, 0.75)

    nav.on_grid(wall_at(1.6, free=True), 0.05)               # too soon to look again
    assert not nav.route.reaches_goal
    nav.on_odom((0.45, 0.75, 0.0), 0.7)
    assert nav.route.reaches_goal and nav.route.margin == 0.075
    assert tuple(nav.points[-1]) == (1.5, 0.75)


def wall_with_gap_at_the_goal_row(first, last):
    """A wall across the arena at x = 1.0 m with free cells `first`..`last` (rows) in it."""
    data = wall_at(0.0, free=True)
    data[:, 20] = 100
    data[first:last + 1, 20] = 0
    return data


def test_a_gap_taken_at_the_tight_margin_is_widened_when_the_odometry_ticks_on():
    """Same look-for-a-better-route as planner_node's on_state, with no new grid or scan."""
    nav = ready_stack(wall_with_gap_at_the_goal_row(12, 18), margin=0.10)   # 5 cm cells: see test_planner_node
    assert nav.route.reaches_goal and nav.route.margin == 0.05, nav.route.margin
    replans = nav.replans
    nav.on_grid(wall_with_gap_at_the_goal_row(9, 21), 0.05)         # now 0.65 m, but too soon
    assert nav.route.margin == 0.05 and nav.replans == replans
    nav.on_odom((0.45, 0.75, 0.0), 0.7)
    assert nav.route.reaches_goal and nav.route.margin == nav.margin == 0.10
    assert nav.replans == replans + 1


def test_recovery_mark_blocks_the_route_until_it_has_faded():
    nav = ready_stack(wall_at(0.0, free=True), mark_lifetime=30.0)
    wall = np.column_stack([np.full(60, 1.0), np.linspace(0.0, 1.5, 60)])   # across the whole arena
    nav.on_replan_request(wall)
    ix, iy = nav.grid.to_cell(1.0, 0.75)
    assert nav.blocked[iy, ix] and not nav.route.reaches_goal

    nav.on_odom((0.45, 0.75, 0.0), 29.0)                     # 29 s of stack time later
    nav.on_grid(wall_at(0.0, free=True), 0.05)
    assert nav.blocked[iy, ix] and not nav.route.reaches_goal

    nav.on_odom((0.45, 0.75, 0.0), 31.0)
    nav.on_grid(wall_at(0.0, free=True), 0.05)
    assert not nav.blocked[iy, ix]
    assert nav.route.reaches_goal and nav.route.margin == 0.075
