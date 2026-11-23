"""planner_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed.

A 3 x 2 m arena the eye shows as all free floor, the robot on the left and
the goal on the right, so the first plan runs straight across.
"""
import numpy as np
import pytest

import fake_ros

RES = 0.05
START, GOAL = (0.3, 1.0), (2.7, 1.0)
# A wall of LiDAR hits across the straight route, like the controller sends after getting stuck.
WALL = [(1.5, y) for y in np.arange(0.6, 1.45, 0.05)]


@pytest.fixture
def node(monkeypatch):
    mod = fake_ros.load('eye_planning.planner_node', monkeypatch)
    return mod.PlannerNode()


def free_floor():
    return np.zeros((int(2.0 / RES), int(3.0 / RES)), dtype=np.int8)


def plan_points(msg):
    return np.array([(p.pose.position.x, p.pose.position.y) for p in msg.poses])


def start(node):
    node.subs['/state'](fake_ros.odometry(*START, 0.0))
    node.subs['/goal'](fake_ros.goal(*GOAL))
    node.subs['/eye/obstacle_grid'](fake_ros.grid(free_floor(), RES))


def test_plans_once_it_has_a_grid_a_pose_and_a_goal(node):
    node.subs['/state'](fake_ros.odometry(*START, 0.0))
    node.subs['/goal'](fake_ros.goal(*GOAL))
    assert not node.pubs['/plan'].sent                       # no grid yet
    node.subs['/eye/obstacle_grid'](fake_ros.grid(free_floor(), RES))
    pts = plan_points(node.pubs['/plan'].last)
    assert np.allclose(pts[0], START) and np.allclose(pts[-1], GOAL)
    assert np.abs(pts[:, 1] - 1.0).max() < 0.05               # straight across
    assert node.pubs['/costmap'].last is not None


def test_replan_request_routes_around_the_lidar_hits(node):
    start(node)
    plans_before = len(node.pubs['/plan'].sent)
    node.subs['/replan_request'](fake_ros.pose_array(WALL))
    assert len(node.pubs['/plan'].sent) == plans_before + 1
    pts = plan_points(node.pubs['/plan'].last)
    assert np.allclose(pts[-1], GOAL)
    wall = np.array(WALL)
    nearest = np.min(np.hypot(pts[:, None, 0] - wall[None, :, 0], pts[:, None, 1] - wall[None, :, 1]),
                     axis=1)
    # Keeps the robot radius plus margin from every hit (less half a cell of rounding).
    assert nearest.min() >= node.robot_radius + node.margin - RES
    assert any('controller stuck' in text for _, text in node.logger.lines)


def test_marks_survive_the_next_grid_from_the_eye(node):
    """The eye keeps calling those cells free floor. The marks must still block them."""
    start(node)
    node.subs['/replan_request'](fake_ros.pose_array(WALL))
    marked = plan_points(node.pubs['/plan'].last)
    node.subs['/eye/obstacle_grid'](fake_ros.grid(free_floor(), RES))
    costmap = np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)
    ix, iy = int(1.5 / RES), int(1.0 / RES)
    assert costmap[iy, ix] == 100
    # The current plan is still clear of them, so the new grid does not cause a replan.
    assert np.array_equal(plan_points(node.pubs['/plan'].last), marked)


def test_empty_request_just_replans(node):
    start(node)
    before = len(node.pubs['/plan'].sent)
    node.subs['/replan_request'](fake_ros.pose_array([]))
    assert len(node.pubs['/plan'].sent) == before + 1
    assert node.marks is None


def test_request_before_any_grid_is_ignored(node):
    node.subs['/state'](fake_ros.odometry(*START, 0.0))
    node.subs['/goal'](fake_ros.goal(*GOAL))
    node.subs['/replan_request'](fake_ros.pose_array(WALL))
    assert not node.pubs['/plan'].sent and node.marks is None


def test_no_route_publishes_an_empty_path(node):
    start(node)
    across = [(1.5, y) for y in np.arange(0.0, 2.01, 0.05)]  # hits wall to wall
    node.subs['/replan_request'](fake_ros.pose_array(across))
    assert node.pubs['/plan'].last.poses == []               # empty path = stop
    assert any(level == 'warn' and 'no route' in text for level, text in node.logger.lines)
