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


def epoch_stamp(t):
    # Compose the epoch and the offset as integers, just as ROS does.
    ns = int(T0) * 1_000_000_000 + round(t * 1e9)
    sec, nsec = divmod(ns, 1_000_000_000)
    return Msg(sec=sec, nanosec=nsec)


def pose_msg(x, y, yaw):
    pose = fake_ros.Pose()
    pose.position.x, pose.position.y = float(x), float(y)
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return pose


def to_bag(rec, goal):
    """The messages sim_node publishes for a recording, as (topic, msg, receive ns)."""
    out = []

    def add(topic, t, msg):
        out.append((int(T0) * 1_000_000_000 + round(t * 1e9), len(out), topic, msg))

    for t, item in zip(rec.data['odom']['t'], rec.events(('odom',))):
        msg = fake_ros.Odometry()
        msg.header.stamp = epoch_stamp(t)
        msg.pose.pose = pose_msg(*item[2]['pose'])
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = map(float, item[2]['twist'])
        add('/odom', t, msg)
    for t, pose in zip(rec.data['truth']['t'], rec.data['truth']['pose']):
        msg = fake_ros.Odometry()
        msg.pose.pose = pose_msg(*pose)
        add('/sim/ground_truth', t, msg)
    for t, pose in zip(rec.data['camera']['t'], rec.data['camera']['pose']):
        msg = fake_ros.PoseStamped()
        msg.pose = pose_msg(*pose)                           # body x along the view, as perception
        add('/eye/camera_pose', t, msg)
    # A fix before the scan of the same step, as run_sim feeds them: scan matching starts from
    # the filter after the fix, so the order is part of what a replay reproduces.
    for t, s, pose, cov in zip(rec.data['fix']['t'], rec.data['fix']['stamp'],
                               rec.data['fix']['pose'], rec.data['fix']['cov']):
        full = np.zeros((6, 6))
        full[np.ix_((0, 1, 5), (0, 1, 5))] = cov
        msg = Msg(header=Msg(stamp=epoch_stamp(s), frame_id='world'),
                  pose=Msg(pose=pose_msg(*pose), covariance=full.ravel().tolist()))
        add('/eye/robot_fix', t, msg)
    for t, ranges in zip(rec.data['scan']['t'], rec.data['scan']['ranges']):
        msg = fake_ros.scan(ranges.astype(float), range_min=0.12, range_max=3.5)
        msg.header.stamp = epoch_stamp(t)
        add('/scan', t, msg)
    for t, s, data in zip(rec.data['grid']['t'], rec.data['grid']['stamp'], rec.data['grid']['data']):
        msg = fake_ros.grid(data, rec.grid_resolution)
        msg.header.stamp = epoch_stamp(s)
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
    for stream in ('odom', 'scan', 'fix', 'grid', 'cmd', 'truth', 'camera'):
        assert converted.count(stream) == rec.count(stream) > 0, stream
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
    assert np.allclose(converted.array('camera', 'pose'), rec.array('camera', 'pose'), atol=1e-9)


def test_a_converted_bag_replays_like_the_original(live, converted):
    original = replay.replay(live['recording'])
    from_bag = replay.replay(converted)
    assert from_bag['replans'] == original['replans']
    assert from_bag['fixes_used'] == original['fixes_used']
    assert np.allclose(from_bag['path'], original['path'])
    assert np.allclose(from_bag['log']['est'][-1], original['log']['est'][-1], atol=1e-6)


def test_invalid_and_clear_beams_replay_with_the_live_map_semantics():
    from eye_planning.costmap import LidarMap
    ranges = [0.0, float('nan'), 5.0, 0.05, 1.0, float('inf'), -float('inf')]
    rec = bag_to_recording.convert_messages(
        [('/scan', fake_ros.scan(ranges, range_min=0.12, range_max=3.5), 0)])
    out = rec.array('scan', 'ranges')[0]
    np.testing.assert_allclose(out, ranges, equal_nan=True)
    live = LidarMap((40, 40), .1)
    offline = LidarMap((40, 40), .1)
    for layer, rays in [(live, ranges), (offline, out)]:
        for _ in range(3):
            layer.update((2., 2., 0.), rays, 2 * np.pi / len(ranges), .12, 3.5)
    np.testing.assert_array_equal(live.percent(), offline.percent())


def test_reject_changed_scan_geometry():
    a = fake_ros.scan([1., 1., 1.])
    b = fake_ros.scan([1., 1., 1.])
    b.angle_min += .1
    with pytest.raises(ValueError, match='scan geometry'):
        bag_to_recording.convert_messages([('/scan', a, 0), ('/scan', b, 100)])


def test_capture_timestamps_keep_nanoseconds_at_epoch_and_zero_is_stale():
    origin = int(T0) * 1_000_000_000
    first, second = fake_ros.Odometry(), fake_ros.Odometry()
    first.header.stamp = Msg(sec=int(T0), nanosec=31)
    rec = bag_to_recording.convert_messages([('/odom', first, origin), ('/odom', second, origin + 72)])
    assert rec.array('odom', 'stamp')[0] == pytest.approx(31e-9, abs=1e-16)
    assert rec.array('odom', 'stamp')[1] < -1.0
    assert rec.array('odom', 't')[1] == pytest.approx(72e-9, abs=1e-16)


def test_older_click_is_ignored_and_wrong_frame_cancels_navigation():
    a, old, bad = (fake_ros.goal(i, .5) for i in (1., 2., 3.))
    a.header.stamp, old.header.stamp = stamp(T0 + 2), stamp(T0 + 1)
    bad.header.frame_id = 'camera'
    rec = bag_to_recording.convert_messages([('/goal', a, 0), ('/goal', old, 1), ('/goal', bad, 2)])
    assert rec.count('goal') == 2
    np.testing.assert_allclose(rec.array('goal', 'xy')[0], [1., .5])
    assert np.isnan(rec.array('goal', 'xy')[1]).all()
    assert rec.meta['goal'] is None


def test_grid_that_changes_size_is_refused():
    msgs = [('/eye/obstacle_grid', fake_ros.grid(np.zeros((4, 6), np.int8), 0.05), 0),
            ('/eye/obstacle_grid', fake_ros.grid(np.zeros((5, 6), np.int8), 0.05), 10)]
    with pytest.raises(ValueError, match='changed size'):
        bag_to_recording.convert_messages(msgs)


def test_timed_goals_and_recorded_outputs_survive_file_roundtrip(tmp_path):
    from recording import Recording
    live_state = fake_ros.Odometry()
    live_state.header.stamp = stamp(T0)
    live_state.pose.pose = pose_msg(.4, .6, .2)
    live_map = fake_ros.grid(np.array([[0, 100], [-1, 50]]), .025)
    live_map.header.stamp = stamp(T0)
    messages = [('/state', live_state), ('/lidar_map', live_map),
                ('/goal', fake_ros.goal(1., .5)), ('/goal', fake_ros.goal(.5, .7))]
    recording = bag_to_recording.convert_messages(
        [(topic, msg, int(T0 * 1e9) + i * 1_000_000_000) for i, (topic, msg) in enumerate(messages)])
    path = tmp_path / 'trial.npz'
    recording.save(path)
    rec = Recording.load(path)
    np.testing.assert_allclose(rec.array('state', 'pose'), [[.4, .6, .2]])
    np.testing.assert_array_equal(rec.array('lidar_map', 'data')[0], [[0, 100], [-1, 50]])
    np.testing.assert_allclose(rec.array('goal', 't'), [2., 3.])
    np.testing.assert_allclose(rec.array('goal', 'xy'), [[1., .5], [.5, .7]])
