"""ekf_node's scan matching, with a fake rclpy (tests/fake_ros.py). No ROS needed.

The arena is 3 x 2 m with one box. The planner's /lidar_map is made from it (walls and the box
occupied), and the scans are simulated from the true pose with the simulator's own LiDAR.
"""
import math

import numpy as np
import pytest

import fake_ros
from eye_sim.sensors import LidarParams, lidar_scan
from eye_sim.world import Box, World

RES = 0.025
WORLD = World(3.0, 2.0, [Box('a', 1.7, 1.1, 0.4, 0.3)])
TRUTH = np.array([0.9, 0.7, 0.4])
OFF = np.array([0.04, -0.03, math.radians(4)])           # where the filter starts: 5 cm, 4 deg out


@pytest.fixture
def make_node(monkeypatch):
    def make(**params):
        mod = fake_ros.load('eye_estimation.ekf_node', monkeypatch, params)
        node = mod.EkfNode()
        node.test_now = 1.1
        monkeypatch.setattr(node, 'ros_now', lambda: node.test_now)
        return node
    return make


def lidar_map(world, stamp):
    """/lidar_map as the planner publishes it: 100 on the wall ring and the boxes, 0 elsewhere."""
    centres = world.cell_centres(RES)
    occupied = np.zeros(centres.shape[:2], dtype=bool)
    occupied[[0, -1], :] = occupied[:, [0, -1]] = True
    for box in world.boxes.values():
        occupied |= world.box_mask(box, centres)
    return fake_ros.stamped(fake_ros.grid(np.where(occupied, 100, 0), RES), stamp)


def scan_from(pose, stamp, world=WORLD):
    ranges = lidar_scan(world, pose, LidarParams(), np.random.default_rng(0))
    return fake_ros.stamped(fake_ros.scan(ranges), stamp)


def start(node, pose, sigma=0.05, stamp=0.90):
    """The first camera fix: the filter starts at `pose`, sigma m and sigma rad unsure."""
    msg = fake_ros.PoseWithCovarianceStamped()
    msg.pose.pose.position.x, msg.pose.pose.position.y = pose[:2]
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
    for i in (0, 7, 35):
        msg.pose.covariance[i] = sigma ** 2
    node.subs['/eye/robot_fix'](fake_ros.stamped(msg, stamp))


def miss(node):
    """(position error m, heading error rad) of the filter against the truth."""
    return (math.hypot(*(node.ekf.x[:2] - TRUTH[:2])),
            abs((node.ekf.x[2] - TRUTH[2] + math.pi) % (2 * math.pi) - math.pi))


def test_scan_matching_moves_the_estimate_toward_the_truth(make_node):
    node = make_node(scan_matching=True)
    start(node, TRUTH + OFF)
    node.subs['/lidar_map'](lidar_map(WORLD, 0.0))
    assert miss(node)[0] > 0.04
    node.subs['/scan'](scan_from(TRUTH, 1.0))
    err, err_yaw = miss(node)
    assert err < 0.02 and err_yaw < math.radians(1.5)


@pytest.mark.parametrize('why', ['off', 'no map', 'map holds the scan'])
def test_scans_are_ignored(make_node, why):
    node = make_node(scan_matching=why != 'off')
    start(node, TRUTH + OFF)
    if why == 'map holds the scan':
        node.subs['/lidar_map'](lidar_map(WORLD, 1.0))       # stamped with the scan: it matches itself
    elif why == 'off':
        node.subs['/lidar_map'](lidar_map(WORLD, 0.0))
    before = node.ekf.x.copy()
    node.subs['/scan'](scan_from(TRUTH, 1.0))
    assert np.array_equal(node.ekf.x, before)


def test_matches_against_the_map_before_the_newest_one(make_node):
    """The newest map already holds the scan; the one before it does not."""
    node = make_node(scan_matching=True)
    start(node, TRUTH + OFF)
    node.subs['/lidar_map'](lidar_map(WORLD, 0.0))
    node.subs['/lidar_map'](fake_ros.stamped(fake_ros.grid(np.zeros((80, 120)), RES), 1.0))  # nothing in it
    node.subs['/scan'](scan_from(TRUTH, 1.0))
    assert miss(node)[0] < 0.02


def test_scan_before_the_first_fix_is_ignored(make_node):
    node = make_node(scan_matching=True)
    node.subs['/lidar_map'](lidar_map(WORLD, 0.0))
    node.subs['/scan'](scan_from(TRUTH, 1.0))
    assert not node.ekf.ready


def test_rejects_stale_or_duplicate_odometry_and_stamps_state_with_capture_time(make_node):
    node = make_node(scan_matching=False)
    start(node, TRUTH)
    publish = node.subs['/odom']
    publish(fake_ros.stamped(fake_ros.odometry(0., 0., 0.), 0.5))
    assert not node.pubs['/state'].sent
    first = fake_ros.stamped(fake_ros.odometry(0., 0., 0.), 1.0)
    publish(first)
    node.test_now = 1.2
    publish(fake_ros.stamped(fake_ros.odometry(1., 0., 0.), 1.0))
    assert len(node.pubs['/state'].sent) == 1
    assert node.pubs['/state'].last.header.stamp == first.header.stamp
    assert np.allclose(node.ekf.x, TRUTH)


def test_only_fresh_accepted_camera_fixes_renew_absolute_stamp(make_node):
    node = make_node(scan_matching=True)
    start(node, TRUTH, stamp=0.05)
    assert not node.ekf.ready
    start(node, TRUTH + OFF, stamp=0.90)
    node.subs['/lidar_map'](lidar_map(WORLD, 0.0))
    node.subs['/scan'](scan_from(TRUTH, 1.0))
    assert miss(node)[0] < 0.02
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0., 0., 0.), 1.02))
    original = node.pubs['/eye/last_absolute_fix'].last
    start(node, TRUTH + 5.0, stamp=1.01)  # gated
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0., 0., 0.), 1.04))
    assert node.pubs['/eye/last_absolute_fix'].last.time_ref == original.time_ref
    start(node, TRUTH, stamp=1.04)
    fresh_odom = fake_ros.stamped(fake_ros.odometry(0., 0., 0.), 1.06)
    node.subs['/odom'](fresh_odom)
    accepted = node.pubs['/eye/last_absolute_fix'].last
    assert accepted.time_ref != original.time_ref
    assert accepted.header.stamp == fresh_odom.header.stamp


def test_reset_forgets_the_pose_until_the_next_fix(make_node):
    node = make_node(scan_matching=False)
    start(node, TRUTH)
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0., 0., 0.), 1.0))
    assert node.ekf.ready and len(node.pubs['/state'].sent) == 1

    node.subs['/eye/reset'](fake_ros.Empty())
    assert not node.ekf.ready
    node.test_now = 1.3
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0.1, 0., 0.), 1.2))
    assert len(node.pubs['/state'].sent) == 1              # nothing until a fix

    elsewhere = np.array([2.0, 1.2, -0.5])                 # the robot was carried
    start(node, elsewhere, stamp=1.25)
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0.1, 0., 0.), 1.28))
    assert len(node.pubs['/state'].sent) == 2
    assert np.allclose(node.ekf.x, elsewhere)
    assert node.ekf.k_d == 0.03 and node.ekf.reset_after == 1.0    # same settings as at launch
