"""bag_to_recording's message conversion, without ROS.

A simulator recording is turned into the messages sim_node would have put in a
bag (fake message objects from fake_ros), converted back, and replayed. Only
read_bag(), the rosbag2 reader, is left untested here.
"""
import math

import numpy as np
import pytest

import bag_to_recording
import fake_ros
import replay
import run_sim
from fake_ros import Msg

T0 = 1700000000.0                  # bag clocks are wall-clock seconds, not zero


def stamp(t):
    sec = math.floor(t)
    return Msg(sec=sec, nanosec=int(round((t - sec) * 1e9)))


def pose_msg(x, y, yaw):
    pose = fake_ros.Pose()
    pose.position.x, pose.position.y = float(x), float(y)
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return pose


def to_bag(rec, goal):
    """The messages sim_node publishes for a recording, as (topic, msg, receive ns)."""
    out = []

    def add(topic, t, msg):
        out.append((int(round((T0 + t) * 1e9)), len(out), topic, msg))

    for t, item in zip(rec.data['odom']['t'], rec.events(('odom',))):
        msg = fake_ros.Odometry()
        msg.pose.pose = pose_msg(*item[2]['pose'])
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = map(float, item[2]['twist'])
        add('/odom', t, msg)
    for t, pose in zip(rec.data['truth']['t'], rec.data['truth']['pose']):
        msg = fake_ros.Odometry()
        msg.pose.pose = pose_msg(*pose)
        add('/sim/ground_truth', t, msg)
    # A fix before the scan of the same step, as run_sim feeds them: scan matching starts from
    # the filter after the fix, so the order is part of what a replay reproduces.
    for t, s, pose, cov in zip(rec.data['fix']['t'], rec.data['fix']['stamp'],
                               rec.data['fix']['pose'], rec.data['fix']['cov']):
        full = np.zeros((6, 6))
        full[np.ix_((0, 1, 5), (0, 1, 5))] = cov
        msg = Msg(header=Msg(stamp=stamp(T0 + s), frame_id='world'),
                  pose=Msg(pose=pose_msg(*pose), covariance=full.ravel().tolist()))
        add('/eye/robot_fix', t, msg)
    for t, ranges in zip(rec.data['scan']['t'], rec.data['scan']['ranges']):
        add('/scan', t, fake_ros.scan(ranges.astype(float), range_min=0.12, range_max=3.5))
    for t, s, data in zip(rec.data['grid']['t'], rec.data['grid']['stamp'], rec.data['grid']['data']):
        msg = fake_ros.grid(data, rec.grid_resolution)
        msg.header.stamp = stamp(T0 + s)
        add('/eye/obstacle_grid', t, msg)
    for t, cmd in zip(rec.data['cmd']['t'], rec.data['cmd']['cmd']):
        msg = fake_ros.Twist()
        msg.linear.x, msg.angular.z = map(float, cmd)
        add('/cmd_vel', t, msg)
    add('/goal', 0.0, fake_ros.goal(*goal))
    add('/rosout', 0.0, Msg())                               # not ours: ignored
    out.sort(key=lambda m: (m[0], m[1]))
    return [(topic, msg, t_ns) for t_ns, _, topic, msg in out]


@pytest.fixture(scope='module')
def live():
    return run_sim.run('realistic', seed=2, record=True)


@pytest.fixture(scope='module')
def converted(live):
    rec = live['recording']
    return bag_to_recording.convert_messages(to_bag(rec, live['sim'].cfg.goal), source='bag test')


def test_every_stream_comes_through(live, converted):
    rec = live['recording']
    for stream in ('odom', 'scan', 'fix', 'grid', 'cmd', 'truth'):
        assert converted.count(stream) == rec.count(stream), stream
    assert converted.meta == {'source': 'bag test', 'goal': list(live['sim'].cfg.goal)}
    assert converted.grid_resolution == rec.grid_resolution
    assert converted.scan_range_min == 0.12


def test_times_are_relative_to_the_first_message(live, converted):
    rec = live['recording']
    # The first message in the fake bag is the /goal at sim time 0, so bag time = sim time.
    assert np.allclose(converted.array('odom', 't'), rec.array('odom', 't'), atol=1e-6)
    # Capture stamps come from headers on the same clock, so the delay survives.
    delay_in = rec.array('fix', 't') - rec.array('fix', 'stamp')
    delay_out = converted.array('fix', 't') - converted.array('fix', 'stamp')
    assert np.allclose(delay_in, delay_out, atol=1e-6)


def test_values_survive(live, converted):
    rec = live['recording']
    assert np.allclose(converted.array('odom', 'pose'), rec.array('odom', 'pose'), atol=1e-9)
    assert np.allclose(converted.array('fix', 'cov'), rec.array('fix', 'cov'))
    assert np.array_equal(converted.array('grid', 'data'), rec.array('grid', 'data'))
    assert np.allclose(converted.array('cmd', 'cmd'), rec.array('cmd', 'cmd'))


def test_a_converted_bag_replays_like_the_original(live, converted):
    original = replay.replay(live['recording'])
    from_bag = replay.replay(converted)
    assert from_bag['replans'] == original['replans']
    assert from_bag['fixes_used'] == original['fixes_used']
    assert np.allclose(from_bag['path'], original['path'])
    assert np.allclose(from_bag['log']['est'][-1], original['log']['est'][-1], atol=1e-6)


def test_no_return_beams_become_inf():
    ranges = [0.0, float('nan'), 5.0, 0.05, 1.0, float('inf')]
    rec = bag_to_recording.convert_messages(
        [('/scan', fake_ros.scan(ranges, range_min=0.12, range_max=3.5), 0)])
    out = rec.array('scan', 'ranges')[0]
    assert np.isinf(out[[0, 1, 2, 3, 5]]).all() and out[4] == pytest.approx(1.0)


def test_grid_that_changes_size_is_refused():
    msgs = [('/eye/obstacle_grid', fake_ros.grid(np.zeros((4, 6), np.int8), 0.05), 0),
            ('/eye/obstacle_grid', fake_ros.grid(np.zeros((5, 6), np.int8), 0.05), 10)]
    with pytest.raises(ValueError, match='changed size'):
        bag_to_recording.convert_messages(msgs)
