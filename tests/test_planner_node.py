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


def box_ahead_scan(distance=1.2, half_width=0.2):
    """A /scan from the start pose (facing +x) that sees a flat obstacle across the route."""
    ranges = np.full(360, np.inf)
    for i in range(360):
        angle = np.deg2rad(i if i < 180 else i - 360)
        if abs(angle) < np.pi / 2 and abs(distance * np.tan(angle)) <= half_width:
            ranges[i] = distance / np.cos(angle)
    return fake_ros.scan(ranges)


def test_scan_adds_lidar_hits_to_the_costmap_and_the_plan_goes_round(node):
    start(node)
    ix, iy = int((START[0] + 1.0) / RES), int(START[1] / RES)
    before = np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)
    assert before[iy, ix] != 100                              # the eye says free floor
    plans_before = len(node.pubs['/plan'].sent)
    node.subs['/scan'](box_ahead_scan(1.0))
    after = np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)
    assert after[iy, ix] == 100                               # the LiDAR says box
    assert len(node.pubs['/plan'].sent) == plans_before + 1   # the straight route was blocked
    pts = plan_points(node.pubs['/plan'].last)
    assert np.allclose(pts[-1], GOAL) and np.abs(pts[:, 1] - 1.0).max() > 0.2   # now goes round


def test_scan_before_a_grid_or_a_pose_is_ignored(node):
    node.subs['/scan'](box_ahead_scan())                      # nothing to put it on yet
    assert not node.pubs['/costmap'].sent and node.lidar is None


def test_scan_publishes_the_lidar_map_for_ekf_node(node):
    start(node)
    assert not node.pubs['/lidar_map'].sent                   # nothing until a scan is in
    node.subs['/scan'](fake_ros.stamped(box_ahead_scan(), 2.5))
    msg = node.pubs['/lidar_map'].last
    data = np.array(msg.data).reshape(free_floor().shape)
    assert (msg.header.frame_id, msg.info.resolution) == ('world', RES)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (2, 500_000_000)   # the scan's time
    assert -1 in data and 0 <= data[data >= 0].min() and data.max() <= 100
    ahead = (int(START[1] / RES), int((START[0] + 1.2) / RES))
    behind = (ahead[0], int((START[0] + 2.0) / RES))
    assert data[ahead] > 70                                   # the box the beams ended on
    assert data[behind] == -1                                 # in its shadow: never seen
    assert np.array_equal(data > 70, node.lidar.occupied())   # what ekf_node matches against


def plans_after_scans(node, *scans):
    before = len(node.pubs['/plan'].sent)
    for scan in scans:
        node.subs['/scan'](scan)
    return len(node.pubs['/plan'].sent) - before


def test_a_box_far_ahead_seen_once_does_not_replan_but_seen_twice_does(node):
    """replan_due() decides: 1.8 m ahead of the robot, further than the 1 m it looks at once."""
    start(node)
    nothing = fake_ros.scan(np.full(360, np.inf))
    assert plans_after_scans(node, box_ahead_scan(2.0), nothing) == 0
    assert node.strikes == 0                                  # it was gone the next time
    assert plans_after_scans(node, box_ahead_scan(2.0), box_ahead_scan(2.0)) == 1
    assert np.abs(plan_points(node.pubs['/plan'].last)[:, 1] - 1.0).max() > 0.2   # now goes round


def test_a_box_within_a_metre_replans_on_the_first_scan(node):
    start(node)
    assert plans_after_scans(node, box_ahead_scan(1.0)) == 1


def test_a_box_far_ahead_replans_once_the_robot_has_come_within_a_metre_of_it(node):
    start(node)
    assert plans_after_scans(node, box_ahead_scan(2.0)) == 0
    node.subs['/state'](fake_ros.odometry(START[0] + 0.8, START[1], 0.0))
    assert plans_after_scans(node, box_ahead_scan(1.2)) == 1  # the same box, 1.2 m ahead less 0.8 m


def test_the_simulators_stack_replans_on_exactly_the_same_scans_as_the_node(node):
    import stack
    box = lambda distance: box_ahead_scan(distance).ranges
    nothing = np.full(360, np.inf)
    scans = [box(2.0), nothing, box(2.0), box(2.0), nothing]
    sim = stack.Stack(GOAL)
    sim.on_fix((*START, 0.0), np.eye(3) * 1e-4)
    sim.on_grid(free_floor(), RES)
    start(node)
    for ranges in scans:
        before = sim.replans, len(node.pubs['/plan'].sent)
        sim.on_scan(ranges)
        node.subs['/scan'](fake_ros.scan(ranges))
        assert sim.replans - before[0] == len(node.pubs['/plan'].sent) - before[1]
    assert sim.replans == 1 + 1                               # the first plan, and the pair
