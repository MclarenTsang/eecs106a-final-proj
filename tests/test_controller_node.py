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

    def monotonic(self):
        return self.t


@pytest.fixture
def make(monkeypatch):
    def _make(**params):
        mod = fake_ros.load('eye_control.controller_node', monkeypatch, params)
        clock = Clock()
        monkeypatch.setattr(mod, 'time', fake_ros.Msg(monotonic=clock.monotonic))
        node = mod.ControllerNode()
        return node, clock
    return _make


def drive(node, clock, pose, seconds, scan=CLEAR, move=True):
    """Tick the node for `seconds`, feeding /state and /scan. Moves `pose` by each command."""
    out = []
    for _ in range(int(round(seconds / DT))):
        node.subs['/state'](fake_ros.odometry(*pose))
        node.subs['/scan'](fake_ros.scan(scan))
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
    node.subs['/plan'](fake_ros.path([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]))
    cmds = drive(node, clock, [0.0, 0.05, 0.3], 15.0)
    assert cmds[:, 0].max() == pytest.approx(0.1)            # reaches the limit, never passes it
    assert (cmds[:, 0] >= 0).all() and (np.abs(cmds[:, 1]) <= 1.0 + 1e-9).all()
    steps = np.abs(np.diff(np.vstack([[0.0, 0.0], cmds]), axis=0))
    assert (steps[:, 0] <= 0.4 * DT + 1e-9).all()
    assert (steps[:, 1] <= 2.0 * DT + 1e-9).all()


def test_reaches_the_goal_and_says_so(make):
    node, clock = make()
    node.subs['/plan'](fake_ros.path([(0.0, 0.0), (1.0, 0.0)]))
    pose = [0.0, 0.0, 0.0]
    cmds = drive(node, clock, pose, 15.0)
    assert math.hypot(pose[0] - 1.0, pose[1]) < 0.05
    assert not cmds[-10:].any()
    assert ('info', 'goal reached') in node.logger.lines


def test_stale_pose_brings_the_robot_to_a_stop(make):
    node, clock = make()
    node.subs['/plan'](fake_ros.path([(0.0, 0.0), (2.0, 0.0)]))
    drive(node, clock, [0.0, 0.0, 0.0], 2.0)
    assert node.pubs['/cmd_vel'].last.linear.x > 0.1
    clock.t += 1.0                                           # EKF goes quiet
    for _ in range(20):
        node.timers[0]()
    assert node.pubs['/cmd_vel'].last.linear.x == 0.0


def test_lidar_slows_and_stops_in_front_of_an_obstacle(make):
    node, clock = make(recovery=False)
    node.subs['/plan'](fake_ros.path([(0.0, 0.0), (2.0, 0.0)]))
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
    node.subs['/plan'](fake_ros.path([(0.0, 0.0), (2.0, 0.0)]))
    behind = list(CLEAR)
    behind[0] = 0.15            # with angle_min = -pi, beam 0 points backwards
    for _ in range(40):
        node.subs['/state'](fake_ros.odometry(0.0, 0.0, 0.0))
        node.subs['/scan'](fake_ros.scan(behind, angle_min=-math.pi,
                                         angle_increment=math.radians(1.0)))
        node.timers[0]()
        clock.t += DT
    assert node.scale == 1.0
    assert node.pubs['/cmd_vel'].last.linear.x > 0.1


def test_stuck_robot_backs_off_and_sends_a_replan_request(make):
    node, clock = make()
    node.subs['/plan'](fake_ros.path([(0.0, 0.0), (2.0, 0.0)]))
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

    node.subs['/plan'](fake_ros.path([(pose[0], pose[1]), (pose[0], 1.0)]))
    assert node.recovery.state == 'tracking'



def test_requires_fresh_lidar_when_lidar_is_enabled(make):
    node, clock = make(recovery=False)
    node.subs['/plan'](fake_ros.path([(0., 0.), (2., 0.)]))

    def tick():
        node.subs['/state'](fake_ros.odometry(0., 0., 0.))
        node.timers[0]()
        clock.t += DT
        return node.pubs['/cmd_vel'].last.linear.x

    assert tick() == 0.0
    node.subs['/scan'](fake_ros.scan([math.nan] * len(CLEAR)))
    assert tick() == 0.0
    node.subs['/scan'](fake_ros.scan(CLEAR))
    assert tick() > 0.0
    clock.t += 0.6
    assert all(tick() == 0.0 for _ in range(5))
    node.subs['/scan'](fake_ros.scan(CLEAR))
    assert tick() > 0.0
