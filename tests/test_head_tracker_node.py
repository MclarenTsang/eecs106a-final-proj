"""head_tracker_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed.

The clock is replaced by a list so a test can say how long it has been since the last fix.
"""
import math
import os

import pytest

import fake_ros
from eye_estimation.head_tracker import pan_command

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = os.path.join(ROOT, 'src', 'eye_perception', 'config', 'tags.yaml')
CAMERA = (1.5, -0.6)
FACING = math.pi / 2


@pytest.fixture
def clock():
    return [0.0]


@pytest.fixture
def make_node(monkeypatch, clock):
    def make(**params):
        mod = fake_ros.load('eye_estimation.head_tracker_node', monkeypatch, params)
        monkeypatch.setattr(mod, 'time', fake_ros.Msg(monotonic=lambda: clock[0]))
        return mod.HeadTrackerNode()
    return make


def camera_pose(x, y, yaw):
    msg = fake_ros.PoseStamped()
    msg.pose.position.x, msg.pose.position.y = x, y
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return msg


def state(x, y, yaw, v=0.0):
    msg = fake_ros.odometry(x, y, yaw)
    msg.twist.twist.linear.x = v
    return msg


def tick(node, clock, t):
    clock[0] = t
    node.timers[0]()
    return node.pubs['/eye/head_cmd'].last.data


def test_state_and_camera_pose_give_a_head_command(make_node, clock):
    node = make_node()
    assert tick(node, clock, 0.0) == pytest.approx(0.0)                # nothing yet: search
    node.subs['/eye/camera_pose'](camera_pose(*CAMERA, FACING))
    node.subs['/state'](state(0.3, 0.3, 0.0))
    node.subs['/eye/robot_fix'](fake_ros.PoseWithCovarianceStamped())
    cmd = tick(node, clock, 0.1)
    assert cmd == pytest.approx(pan_command((0.3, 0.3), CAMERA, FACING, 0.0))
    assert cmd > 0.5                                                   # robot is well to the left


def test_it_leads_the_robot_with_the_twist_in_state(make_node, clock):
    node = make_node(deadband_deg=1.0)
    node.subs['/eye/camera_pose'](camera_pose(*CAMERA, FACING))
    node.subs['/state'](state(1.5, 0.9, 0.0, v=0.4))                   # ahead of Reachy, driving +x
    node.subs['/eye/robot_fix'](fake_ros.PoseWithCovarianceStamped())
    assert tick(node, clock, 0.1) == pytest.approx(
        pan_command((1.7, 0.9), CAMERA, FACING, 0.0, math.radians(1.0)))


def test_with_no_fix_for_a_second_the_head_sweeps_and_a_fix_brings_it_back(make_node, clock):
    node = make_node()
    node.subs['/eye/camera_pose'](camera_pose(*CAMERA, FACING))
    node.subs['/state'](state(0.3, 0.3, 0.0))
    node.subs['/eye/robot_fix'](fake_ros.PoseWithCovarianceStamped())
    aimed = tick(node, clock, 0.1)
    assert tick(node, clock, 1.0) == aimed
    sweep = [tick(node, clock, 1.2 + 0.1 * k) for k in range(30)]
    assert max(abs(c - aimed) for c in sweep) > math.radians(10.0)
    node.subs['/eye/robot_fix'](fake_ros.PoseWithCovarianceStamped())  # clock is at 4.1
    assert abs(tick(node, clock, 4.2) - aimed) <= math.radians(15.0)
    assert tick(node, clock, 4.3) == tick(node, clock, 4.4)


def test_tags_file_and_view_width_give_it_anchors_to_keep_in_view(make_node, clock):
    plain = make_node(view_width_deg=20.0)
    anchored = make_node(tags_file=TAGS, view_width_deg=20.0)
    for node in (plain, anchored):
        node.subs['/eye/camera_pose'](camera_pose(*CAMERA, FACING))
        node.subs['/state'](state(2.9, 0.2, 0.0))                      # 8 deg off anchor (3, 0)
        node.subs['/eye/robot_fix'](fake_ros.PoseWithCovarianceStamped())
    assert len(anchored.tracker.anchors) == 4 and not plain.tracker.anchors
    assert tick(anchored, clock, 0.1) < tick(plain, clock, 0.1)        # turned a little towards it


def test_base_facing_is_re_estimated_from_the_camera_pose(make_node, clock):
    node = make_node(base_facing=FACING + math.radians(20.0))
    node.subs['/state'](state(1.5, 0.9, 0.0))
    cmd = tick(node, clock, 0.0)                                       # steady from here on
    clock[0] = 1.5
    node.subs['/eye/camera_pose'](camera_pose(*CAMERA, FACING + cmd))  # the head obeyed it
    assert node.tracker.base_facing == pytest.approx(FACING)
