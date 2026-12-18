"""controller_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed.

Drives the node's callbacks by hand: a straight path along +x, a pose that
the test moves the way the published commands say, and LiDAR scans.
"""
import math

import numpy as np
import pytest

import fake_ros

DT = 0.05
CLEAR = [math.inf] * 360


class Clock:
    def __init__(self):
        self.t = 100.0
        self.ros_offset = 0.0

    def monotonic(self):
        return self.t

    def ros_now(self):
        return self.t + self.ros_offset


@pytest.fixture
def make(monkeypatch):
    def _make(**params):
        mod = fake_ros.load('eye_control.controller_node', monkeypatch, params)
        clock = Clock()
        monkeypatch.setattr(mod, 'time', fake_ros.Msg(monotonic=clock.monotonic))
        node = mod.ControllerNode()
        monkeypatch.setattr(node, 'ros_now', clock.ros_now)
        return node, clock
    return _make


def state(node, clock, pose, *, stamp=None, sigma=0.01, yaw_sigma=0.03):
    msg = fake_ros.odometry(*pose)
    msg.pose.covariance[0] = msg.pose.covariance[7] = sigma ** 2
    msg.pose.covariance[35] = yaw_sigma ** 2
    node.subs['/state'](fake_ros.stamped(msg, clock.ros_now() if stamp is None else stamp))


def absolute(node, clock, *, capture=None, effective=None):
    msg = fake_ros.TimeReference()
    msg.time_ref = fake_ros.stamped(fake_ros.Odometry(), clock.ros_now() - 0.1
                                   if capture is None else capture).header.stamp
    node.subs['/eye/last_absolute_fix'](fake_ros.stamped(msg, clock.ros_now()
                                                       if effective is None else effective))


def scan_at(node, clock, ranges=CLEAR, *, stamp=None, **geometry):
    node.subs['/scan'](fake_ros.stamped(fake_ros.scan(ranges, **geometry),
                                      clock.ros_now() if stamp is None else stamp))


def set_route(node, clock, points, goal=None):
    goal = fake_ros.goal(*(points[-1] if goal is None else goal))
    node.subs['/goal'](goal)
    node.subs['/eye/plan_goal'](fake_ros.stamped(goal, clock.t))
    node.subs['/plan'](fake_ros.stamped(fake_ros.path(points), clock.t))


def drive(node, clock, pose, seconds, scan=CLEAR, move=True):
    """Tick the node for `seconds`, feeding /state and /scan. Moves `pose` by each command."""
    out = []
    for _ in range(int(round(seconds / DT))):
        state(node, clock, pose)
        absolute(node, clock)
        scan_at(node, clock, scan)
        node.timers[0]()
        cmd = node.pubs['/cmd_vel'].last
        v, w = cmd.linear.x, cmd.angular.z
        out.append((v, w))
        if move:
            pose[0] += v * math.cos(pose[2]) * DT
            pose[1] += v * math.sin(pose[2]) * DT
            pose[2] += w * DT
        clock.t += DT
    return np.array(out)


def test_stops_without_a_pose_or_a_path(make):
    node, clock = make()
    node.timers[0]()
    cmd = node.pubs['/cmd_vel'].last
    assert (cmd.linear.x, cmd.angular.z) == (0.0, 0.0)
    cmds = drive(node, clock, [0.0, 0.0, 0.0], 1.0)          # pose but no path
    assert not cmds.any()


def test_commands_respect_the_limits_from_parameters(make):
    node, clock = make(v_max=0.1, w_max=1.0, a_max=0.4, alpha_max=2.0)
    set_route(node, clock, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
    cmds = drive(node, clock, [0.0, 0.05, 0.3], 15.0)
    assert cmds[:, 0].max() == pytest.approx(0.1)            # reaches the limit, never passes it
    assert (cmds[:, 0] >= 0).all() and (np.abs(cmds[:, 1]) <= 1.0 + 1e-9).all()
    steps = np.abs(np.diff(np.vstack([[0.0, 0.0], cmds]), axis=0))
    assert (steps[:, 0] <= 0.4 * DT + 1e-9).all()
    assert (steps[:, 1] <= 2.0 * DT + 1e-9).all()


def test_reaches_the_goal_and_says_so(make):
    node, clock = make()
    set_route(node, clock, [(0.0, 0.0), (1.0, 0.0)])
    pose = [0.0, 0.0, 0.0]
    cmds = drive(node, clock, pose, 15.0)
    assert math.hypot(pose[0] - 1.0, pose[1]) < 0.05
    assert not cmds[-10:].any()
    assert ('info', 'goal reached') in node.logger.lines


def test_arrival_holds_through_pose_drift_and_a_replan_until_a_new_goal(make):
    node, clock = make()
    goal = (1.0, 0.0)
    set_route(node, clock, [(0.0, 0.0), goal])
    drive(node, clock, [*goal, 0.0], DT)
    assert node.goal_reached

    pose = [0.85, 0.0, 0.0]
    node.subs['/eye/plan_goal'](fake_ros.stamped(fake_ros.goal(*goal), clock.t))
    node.subs['/plan'](fake_ros.stamped(fake_ros.path([tuple(pose[:2]), goal]), clock.t))
    assert not drive(node, clock, pose, 6.0, move=False).any()
    assert not node.pubs['/replan_request'].sent

    set_route(node, clock, [tuple(pose[:2]), (1.5, 0.0)])
    assert drive(node, clock, pose, 0.5)[:, 0].max() > 0.0


def test_feedback_linearization_finishes_with_axle_at_goal(make):
    node, clock = make(controller='feedback_lin')
    set_route(node, clock, [(0., 0.), (1., 0.)])
    # The point ahead of the axle is already at the controller's extended endpoint.
    pose = [1.1, -0.1, math.pi / 2.0]
    drive(node, clock, pose, DT)
    assert ('info', 'goal reached') not in node.logger.lines
    drive(node, clock, pose, 12.0)
    assert math.dist(pose[:2], (1., 0.)) < node.ctrl.lim.goal_tol
    assert ('info', 'goal reached') in node.logger.lines


def test_stale_pose_brings_the_robot_to_a_stop(make):
    node, clock = make()
    set_route(node, clock, [(0.0, 0.0), (2.0, 0.0)])
    drive(node, clock, [0.0, 0.0, 0.0], 2.0)
    assert node.pubs['/cmd_vel'].last.linear.x > 0.1
    clock.t += 1.0                                           # EKF goes quiet
    node.timers[0]()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0


def test_lidar_slows_and_stops_in_front_of_an_obstacle(make):
    node, clock = make(recovery=False)
    set_route(node, clock, [(0.0, 0.0), (2.0, 0.0)])
    ahead = list(CLEAR)
    ahead[0] = 0.35                                          # halfway between stop and slow
    cmds = drive(node, clock, [0.0, 0.0, 0.0], 3.0, scan=ahead, move=False)
    assert 0.0 < cmds[-1, 0] < 0.18
    ahead[0] = 0.15                                          # inside the stop distance
    cmds = drive(node, clock, [0.0, 0.0, 0.0], 10.0, scan=ahead, move=False)
    assert cmds[-1, 0] == 0.0 and (cmds[:, 0] >= 0).all()     # recovery off: never backs up
    assert not node.pubs['/replan_request'].sent


def test_obstacle_behind_does_not_stop_it_whatever_the_scan_layout(make):
    node, clock = make()
    set_route(node, clock, [(0.0, 0.0), (2.0, 0.0)])
    behind = list(CLEAR)
    behind[0] = 0.15            # with angle_min = -pi, beam 0 points backwards
    for _ in range(40):
        state(node, clock, (0.0, 0.0, 0.0))
        absolute(node, clock)
        scan_at(node, clock, behind, angle_min=-math.pi, angle_increment=math.radians(1.0))
        node.timers[0]()
        clock.t += DT
    assert node.scale == 1.0
    assert node.pubs['/cmd_vel'].last.linear.x > 0.1


def test_stuck_robot_backs_off_and_sends_a_replan_request(make):
    node, clock = make()
    set_route(node, clock, [(0.0, 0.0), (2.0, 0.0)])
    pose = [0.5, 0.0, 0.0]
    ahead = list(CLEAR)
    ahead[0] = ahead[1] = ahead[359] = 0.15                  # a box 15 cm ahead, moving with us
    cmds = drive(node, clock, pose, 8.0, scan=ahead)
    assert (cmds[:, 0] < 0).any(), 'never backed up'
    assert cmds[:, 0].min() >= -node.ctrl.lim.v_reverse - 1e-9
    assert pose[0] == pytest.approx(0.5 - 0.15, abs=0.03)    # backed off about 15 cm

    sent = node.pubs['/replan_request'].sent
    assert len(sent) == 1
    req = sent[0]
    assert req.header.frame_id == 'world'
    hits = np.array([(p.position.x, p.position.y) for p in req.poses])
    assert len(hits) == 3
    # The scan is relative to the robot, so the hits are 15 cm ahead of where it ended up.
    assert np.allclose(hits[:, 0], pose[0] + 0.15, atol=0.01)
    assert np.abs(hits[:, 1]).max() < 0.01
    assert any(level == 'warn' and 'stuck' in text for level, text in node.logger.lines)

    set_route(node, clock, [(pose[0], pose[1]), (pose[0], 1.0)])
    assert node.recovery.state == 'tracking'



def test_requires_fresh_lidar_when_lidar_is_enabled(make):
    node, clock = make(recovery=False)
    set_route(node, clock, [(0., 0.), (2., 0.)])

    def tick():
        state(node, clock, (0., 0., 0.))
        absolute(node, clock)
        node.timers[0]()
        clock.t += DT
        return node.pubs['/cmd_vel'].last.linear.x

    assert tick() == 0.0
    scan_at(node, clock, [math.nan] * len(CLEAR))
    assert tick() == 0.0
    scan_at(node, clock)
    assert tick() > 0.0
    clock.t += 0.6
    assert all(tick() == 0.0 for _ in range(5))
    scan_at(node, clock)
    assert tick() > 0.0


@pytest.mark.parametrize('late', ['state', 'scan'])
def test_fresh_callbacks_cannot_hide_delayed_source_stamps(make, late):
    node, clock = make()
    set_route(node, clock, [(0., 0.), (2., 0.)])
    drive(node, clock, [0., 0., 0.], 1., move=False)
    assert node.pubs['/cmd_vel'].last.linear.x > 0.1
    for _ in range(16):
        state(node, clock, (0., 0., 0.), stamp=clock.t - 0.8 if late == 'state' else clock.t)
        scan_at(node, clock, stamp=clock.t - 0.8 if late == 'scan' else clock.t)
        absolute(node, clock)
        node.tick()
        clock.t += DT
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0
    assert node.pubs['/cmd_vel'].last.angular.z == 0.0


def test_callback_timeout_also_stops_with_a_frozen_source_clock(make):
    node, clock = make()
    set_route(node, clock, [(0., 0.), (2., 0.)])
    drive(node, clock, [0., 0.1, 0.], 1., move=False)
    before = node.pubs['/cmd_vel'].last
    assert before.linear.x > 0.0 and before.angular.z != 0.0
    clock.t += 0.6
    clock.ros_offset -= 0.6
    node.tick()
    stop = node.pubs['/cmd_vel'].last
    assert (stop.linear.x, stop.angular.z) == (0.0, 0.0)


def test_camera_blackout_coasts_then_stops_and_waits_for_corrected_state(make):
    node, clock = make(use_lidar=False)
    set_route(node, clock, [(0., 0.), (2., 0.)])
    pose = (0., 0., 0.)
    state(node, clock, pose)
    absolute(node, clock)
    node.tick()
    clock.t += 2.0
    state(node, clock, pose)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x > 0.0
    clock.t += 2.0
    state(node, clock, pose)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0
    clock.t += DT
    absolute(node, clock)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0
    state(node, clock, pose)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x > 0.0


def test_pose_uncertainty_slows_and_then_stops_without_a_lidar_override(make):
    node, clock = make(use_lidar=False)
    set_route(node, clock, [(0., 0.), (2., 0.)])
    for _ in range(20):
        state(node, clock, (0., 0., 0.), sigma=0.10)
        absolute(node, clock)
        node.tick()
        clock.t += DT
    assert node.pubs['/cmd_vel'].last.linear.x == pytest.approx(0.09)
    state(node, clock, (0., 0., 0.), yaw_sigma=0.6)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0


def test_partial_route_endpoint_does_not_count_as_goal_arrival(make):
    node, clock = make(use_lidar=False)
    set_route(node, clock, [(0., 0.), (1., 0.)], goal=(2., 0.))
    state(node, clock, (1., 0., 0.))
    absolute(node, clock)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0
    assert ('info', 'goal reached') not in node.logger.lines
    assert any('partial route completed' in line for _, line in node.logger.lines)


@pytest.mark.parametrize('plan_first', [True, False])
def test_unstamped_new_goal_waits_for_its_route_in_either_delivery_order(make, plan_first):
    node, clock = make(use_lidar=False)
    old = fake_ros.stamped(fake_ros.goal(2., 0.), clock.t - DT)
    node.subs['/goal'](old)
    set_route(node, clock, [(0., 0.), (2., 0.)])
    state(node, clock, (0., 0., 0.))
    absolute(node, clock)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x > 0.0

    clock.t += DT
    clicked = fake_ros.goal(3., 0.)
    route = fake_ros.stamped(fake_ros.path([(0., 0.), (1., 0.)]), clock.t)
    companion = fake_ros.stamped(fake_ros.goal(3., 0.), clock.t)
    if plan_first:
        node.subs['/plan'](route)
        node.subs['/eye/plan_goal'](companion)
        node.tick()
        assert node.pubs['/cmd_vel'].last.linear.x == 0.0
        node.subs['/goal'](clicked)
    else:
        node.subs['/goal'](clicked)
        node.tick()
        assert node.pubs['/cmd_vel'].last.linear.x == 0.0
        node.subs['/eye/plan_goal'](companion)
        node.subs['/plan'](route)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x > 0.0


def test_invalid_goal_and_empty_plan_have_authority_to_stop(make):
    node, clock = make(use_lidar=False)
    set_route(node, clock, [(0., 0.), (2., 0.)])
    state(node, clock, (0., 0., 0.))
    absolute(node, clock)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x > 0.0
    clock.t += DT
    invalid = fake_ros.goal(2., 0.)
    invalid.header.frame_id = 'odom'
    node.subs['/goal'](invalid)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0
    node.subs['/goal'](fake_ros.goal(2., 0.))
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0

    clock.t += DT
    set_route(node, clock, [(0., 0.), (2., 0.)])
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x > 0.0
    node.subs['/plan'](fake_ros.stamped(fake_ros.path([]), clock.t + DT))
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0


def test_laser_heading_determines_which_cones_were_seen(make):
    node, clock = make(laser_x=-0.05, laser_yaw=math.pi)
    set_route(node, clock, [(0., 0.), (2., 0.)])
    state(node, clock, (0., 0., 0.))
    absolute(node, clock)
    scan_at(node, clock, [math.inf] * 20, angle_min=-0.18, angle_increment=0.02)
    node.tick()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0
    clock.t += DT
    scan_at(node, clock, [0.22] * 20, angle_min=math.pi - 0.18, angle_increment=0.02)
    node.tick()
    assert node.rear == 0.0
    assert node.scale == 0.0  # wall 22 cm from a scanner set back 5 cm is inside the axle stop


def test_fix_markers_only_on_actual_pause_and_clear(make):
    node, clock = make(absolute_fix_timeout=2.)
    set_route(node, clock, [(0., 0.), (1., 0.)])
    for dt, update in [(0., True), (1., False), (1.2, False), (.1, False), (.1, True)]:
        clock.t += dt
        state(node, clock, (0., 0., 0.))
        if update:
            absolute(node, clock)
        scan_at(node, clock)
        node.tick()
    assert [s for _, s in node.logger.lines if s.startswith('eve:')] == ['eve:fix_pause', 'eve:fix_clear']
