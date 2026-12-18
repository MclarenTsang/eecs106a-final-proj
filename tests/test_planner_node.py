"""planner_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed.

A 3 x 2 m arena the eye shows as all free floor, the robot on the left and
the goal on the right, so the first plan runs straight across.
"""
import math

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


def start(node, stamp=0.0):
    node.subs['/state'](fake_ros.stamped(fake_ros.odometry(*START, 0.0), stamp))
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


def blocked_floor():
    return np.full(free_floor().shape, 100, dtype=np.int8)


def test_no_route_publishes_an_empty_path(node):
    """Nowhere to go at all (every cell is a box): not even a point short of the goal."""
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_grid(fake_ros.grid(blocked_floor(), RES))
    node.on_goal(fake_ros.goal(*GOAL))
    assert node.pubs['/plan'].last.poses == []               # empty path = stop
    assert any(level == 'warn' and 'no route' in text for level, text in node.logger.lines)


def test_a_wall_across_the_arena_gives_a_plan_that_stops_at_it(node):
    start(node)
    across = [(1.5, y) for y in np.arange(0.0, 2.01, 0.05)]  # hits wall to wall
    node.subs['/replan_request'](fake_ros.pose_array(across))
    pts = plan_points(node.pubs['/plan'].last)
    assert 1.0 < pts[-1][0] < 1.5 and not np.allclose(pts[-1], GOAL)
    assert any(level == 'warn' and 'goal is blocked' in text for level, text in node.logger.lines)


def test_no_route_rate_limits_grid_retries_without_delaying_new_goals(node):
    node.on_state(fake_ros.odometry(*START, 0.0))
    grid = fake_ros.grid(blocked_floor(), RES)
    node.subs['/eye/obstacle_grid'](grid)
    node.subs['/goal'](fake_ros.goal(*GOAL))
    assert node.pubs['/plan'].last.poses == []
    attempts = len(node.pubs['/plan'].sent)
    node.retry_no_path_at = float('inf')
    node.subs['/eye/obstacle_grid'](grid)
    assert len(node.pubs['/plan'].sent) == attempts
    node.retry_no_path_at = 0.0
    node.subs['/eye/obstacle_grid'](grid)
    assert len(node.pubs['/plan'].sent) == attempts + 1
    node.retry_no_path_at = float('inf')
    node.subs['/goal'](fake_ros.goal(0.6, 1.0))
    assert len(node.pubs['/plan'].sent) == attempts + 2     # a new goal is tried at once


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
    # One hit is not enough to mark a cell: the box must be seen on two scans in a row.
    assert plans_after_scans(node, box_ahead_scan(1.0)) == 0
    assert plans_after_scans(node, box_ahead_scan(1.0)) == 1
    after = np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)
    assert after[iy, ix] == 100                               # the LiDAR says box
    assert len(node.pubs['/plan'].sent) == plans_before + 1   # the straight route was blocked
    pts = plan_points(node.pubs['/plan'].last)
    assert np.allclose(pts[-1], GOAL) and np.abs(pts[:, 1] - 1.0).max() > 0.2   # now goes round


def test_scan_before_a_grid_or_a_pose_is_ignored(node):
    node.subs['/scan'](box_ahead_scan())                      # nothing to put it on yet
    assert not node.pubs['/costmap'].sent and node.lidar is None


def test_scan_publishes_the_lidar_map_for_ekf_node(node):
    start(node, stamp=2.5)
    assert not node.pubs['/lidar_map'].sent                   # nothing until a scan is in
    node.subs['/scan'](fake_ros.stamped(box_ahead_scan(), 2.5))
    assert len(node.pubs['/lidar_map'].sent) == 1
    node.subs['/state'](fake_ros.stamped(fake_ros.odometry(*START, 0.0), 2.6))
    node.subs['/scan'](fake_ros.stamped(box_ahead_scan(), 2.6))   # a hit is a wall once seen twice
    msg = node.pubs['/lidar_map'].last
    data = np.array(msg.data).reshape(free_floor().shape)
    assert (msg.header.frame_id, msg.info.resolution) == ('world', RES)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (2, 600_000_000)   # the scan's time
    assert -1 in data and 0 <= data[data >= 0].min() and data.max() <= 100
    ahead = (int(START[1] / RES), int((START[0] + 1.2) / RES))
    behind = (ahead[0], int((START[0] + 2.0) / RES))
    assert data[ahead] > 70                                   # the box the beams ended on
    assert data[behind] == -1                                 # in its shadow: never seen
    assert np.array_equal(data > 70, node.lidar.occupied())   # what ekf_node matches against


def test_scan_waits_for_bracketing_state_and_applies_laser_extrinsic(monkeypatch):
    mod = fake_ros.load('eye_planning.planner_node', monkeypatch,
                        params={'laser_x': 0.1, 'laser_y': -0.15, 'laser_yaw': -np.pi / 2})
    node = mod.PlannerNode()
    node.on_grid(fake_ros.grid(free_floor(), RES))
    node.on_state(fake_ros.stamped(fake_ros.odometry(0.55, 0.55, np.pi / 4), 10.0))
    scan = fake_ros.scan([0.5], angle_increment=0.02)
    node.on_scan(fake_ros.stamped(scan, 10.1))
    assert not node.pubs['/lidar_map'].sent

    node.on_state(fake_ros.stamped(fake_ros.odometry(0.95, 0.85, 3 * np.pi / 4), 10.2))
    # At the capture time the axle was at (0.75, 0.70, pi/2), so the laser was at
    # (0.90, 0.80, 0) and its +x beam ended at (1.40, 0.80).
    # (One hit leaves the cell short of occupied: look for the cell the hit raised.)
    actual = np.argwhere(node.lidar.logodds > 0)
    centre = np.array([node.grid.to_world(ix, iy) for iy, ix in actual])
    assert actual.shape == (1, 2) and np.linalg.norm(centre[0] - (1.4, 0.8)) <= RES
    assert node.pubs['/lidar_map'].last.header.stamp == scan.header.stamp

    node.on_scan(fake_ros.stamped(fake_ros.scan([0.8], angle_increment=0.02), 9.9))
    assert len(node.pubs['/lidar_map'].sent) == 1


def box_near_goal():
    """A 3 x 3 cell box beside the goal: the goal cell is free but inside its keep-out zone."""
    data = free_floor()
    gx, gy = int(GOAL[0] / RES) + 3, int(GOAL[1] / RES)
    data[gy - 1:gy + 2, gx - 1:gx + 2] = 100
    return data


def test_a_goal_inside_a_keep_out_zone_gets_a_plan_that_ends_short(node):
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_grid(fake_ros.grid(box_near_goal(), RES))
    node.on_goal(fake_ros.goal(*GOAL))
    pts = plan_points(node.pubs['/plan'].last)
    assert len(pts) > 1 and np.allclose(pts[0], START)
    short = math.dist(pts[-1], GOAL)
    assert 0.02 < short < 0.4                                 # as near as it can get
    assert node.goal == GOAL
    requested = node.pubs['/eye/plan_goal'].last
    assert (requested.pose.position.x, requested.pose.position.y) == GOAL   # still the click
    assert any(level == 'warn' and 'goal is blocked' in text and 'cm short' in text
               for level, text in node.logger.lines)
    assert not any('no route' in text for _, text in node.logger.lines)


def test_a_click_in_a_box_ends_short_then_reaches_the_goal_when_the_box_goes(node):
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_grid(fake_ros.grid(free_floor(), RES))
    data = free_floor()
    gx, gy = node.grid.to_cell(*GOAL)
    data[gy, gx] = 100
    node.on_grid(fake_ros.grid(data, RES))
    node.on_goal(fake_ros.goal(*GOAL))
    assert node.pubs['/plan'].last.poses
    assert tuple(plan_points(node.pubs['/plan'].last)[-1]) != GOAL
    assert node.goal == GOAL
    node.upgrade_at = 0.0
    node.on_grid(fake_ros.grid(free_floor(), RES))
    assert tuple(plan_points(node.pubs['/plan'].last)[-1]) == GOAL


def test_a_better_route_is_published_once_when_the_obstacle_goes_and_not_before(node):
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_goal(fake_ros.goal(*GOAL))
    node.on_grid(fake_ros.grid(box_near_goal(), RES))
    short = plan_points(node.pubs['/plan'].last)[-1]
    assert not np.allclose(short, GOAL)
    sent = len(node.pubs['/plan'].sent)

    node.upgrade_at = 0.0
    node.on_grid(fake_ros.grid(box_near_goal(), RES))         # nothing changed: nothing better
    node.upgrade_at = 0.0
    node.on_state(fake_ros.odometry(*START, 0.0))
    assert len(node.pubs['/plan'].sent) == sent

    node.upgrade_at = float('inf')                            # the box goes, but too soon to look
    node.on_grid(fake_ros.grid(free_floor(), RES))
    assert len(node.pubs['/plan'].sent) == sent

    node.upgrade_at = 0.0
    node.on_grid(fake_ros.grid(free_floor(), RES))
    assert len(node.pubs['/plan'].sent) == sent + 1
    assert tuple(plan_points(node.pubs['/plan'].last)[-1]) == GOAL
    assert node.pubs['/eye/plan_goal'].sent[-1].header.stamp == node.pubs['/plan'].last.header.stamp

    node.upgrade_at = 0.0                                     # a route to the goal: no more looking
    node.on_grid(fake_ros.grid(free_floor(), RES))
    node.on_state(fake_ros.odometry(*START, 0.0))
    assert len(node.pubs['/plan'].sent) == sent + 1


@pytest.fixture
def coarse_node(monkeypatch):
    """A node with a 10 cm margin. These tests use 5 cm cells, and there the keep-out zone grows in
    whole cells: 7.5 cm and 5 cm both round to 3 cells, so only a wider normal margin (4 cells)
    makes a gap that the normal zone closes and the tight one (3 cells) leaves open."""
    mod = fake_ros.load('eye_planning.planner_node', monkeypatch, params={'margin': 0.10})
    return mod.PlannerNode()


def wall_with_gap(first=17, last=23):
    """A wall across the arena with free cells `first`..`last` in it. Seven cells (35 cm) fit the
    21 cm robot at the tight margin (3 cells each side) but not at the normal one (4 cells)."""
    data = free_floor()
    data[:, int(1.5 / RES)] = 100
    data[first:last + 1, int(1.5 / RES)] = 0
    return data


def test_a_gap_only_passable_at_the_tight_margin_gets_a_plan_and_a_tight_costmap(coarse_node):
    node = coarse_node
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_goal(fake_ros.goal(*GOAL))
    node.on_grid(fake_ros.grid(wall_with_gap(), RES))
    pts = plan_points(node.pubs['/plan'].last)
    assert np.allclose(pts[-1], GOAL)                         # all the way to the goal
    assert node.route.margin == node.tight_margin < node.margin
    assert any(level == 'warn' and '5 cm clearance' in text for level, text in node.logger.lines)
    cross = pts[np.argmin(np.abs(pts[:, 0] - 1.5))]
    assert 0.9 < cross[1] < 1.1                               # through the gap

    def costmap():
        return np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)

    gap = (20, int(1.5 / RES))                                # (iy, ix) in the middle of the gap
    assert costmap()[gap] != 100                              # the tight zone leaves it open
    sent = len(node.pubs['/plan'].sent)
    node.on_grid(fake_ros.grid(wall_with_gap(), RES))         # same picture again
    assert costmap()[gap] != 100 and len(node.pubs['/plan'].sent) == sent
    # The normal zone would have closed it: that is why the route is a tight one.
    from eye_planning.costmap import build_cost
    blocked, _ = build_cost(node.grid, node.robot_radius, node.margin)
    assert blocked[gap]


def test_a_gap_too_narrow_even_for_the_tight_margin_stops_short(coarse_node):
    node = coarse_node
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_goal(fake_ros.goal(*GOAL))
    data = wall_with_gap(18, 20)                               # a 15 cm slot
    node.on_grid(fake_ros.grid(data, RES))
    pts = plan_points(node.pubs['/plan'].last)
    assert pts[-1][0] < 1.5 and not np.allclose(pts[-1], GOAL)


def test_a_mark_blocks_at_first_and_stops_blocking_after_the_lifetime(node):
    clock = {'t': 100.0}
    node.get_clock = lambda: fake_ros.Msg(now=lambda: fake_ros.Msg(
        to_msg=lambda: fake_ros.Msg(sec=int(clock['t']), nanosec=0)))
    start(node)
    ix, iy = int(1.5 / RES), int(1.0 / RES)

    def costmap():
        return np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)

    across = [(1.5, y) for y in np.arange(0.0, 2.01, 0.05)]
    node.subs['/replan_request'](fake_ros.pose_array(across))
    assert node.blocked[iy, ix]
    assert not np.allclose(plan_points(node.pubs['/plan'].last)[-1], GOAL)

    clock['t'] += node.mark_lifetime - 1.0                    # still fresh
    node.upgrade_at = 0.0
    node.subs['/eye/obstacle_grid'](fake_ros.grid(free_floor(), RES))
    assert costmap()[iy, ix] == 100
    assert not np.allclose(plan_points(node.pubs['/plan'].last)[-1], GOAL)

    clock['t'] += 2.0                                         # faded
    node.upgrade_at = 0.0
    node.subs['/eye/obstacle_grid'](fake_ros.grid(free_floor(), RES))
    assert costmap()[iy, ix] != 100
    assert np.allclose(plan_points(node.pubs['/plan'].last)[-1], GOAL)


def test_marking_again_refreshes_the_lifetime(node):
    clock = {'t': 0.0}
    node.get_clock = lambda: fake_ros.Msg(now=lambda: fake_ros.Msg(
        to_msg=lambda: fake_ros.Msg(sec=int(clock['t']), nanosec=0)))
    start(node)
    ix, iy = int(1.5 / RES), int(1.0 / RES)
    node.subs['/replan_request'](fake_ros.pose_array(WALL))
    clock['t'] = node.mark_lifetime - 1.0
    node.subs['/replan_request'](fake_ros.pose_array(WALL))
    clock['t'] = node.mark_lifetime + 5.0                     # the first marks have faded
    node.subs['/eye/obstacle_grid'](fake_ros.grid(free_floor(), RES))
    assert np.array(node.pubs['/costmap'].last.data).reshape(free_floor().shape)[iy, ix] == 100


def test_frontier_replans_on_approach_after_space_opens(monkeypatch):
    mod = fake_ros.load('eye_planning.planner_node', monkeypatch,
                        params={'require_lidar_clearance': True})
    node = mod.PlannerNode()
    data = free_floor()
    data[:, 28:] = -1
    node.on_state(fake_ros.odometry(*START, 0.0))
    node.on_goal(fake_ros.goal(*GOAL))
    node.on_grid(fake_ros.grid(data, RES))
    partial = tuple(plan_points(node.pubs['/plan'].last)[-1])
    assert partial[0] < 1.4
    assert any('observed frontier' in line for _, line in node.logger.lines)

    node.on_grid(fake_ros.grid(free_floor(), RES))
    assert tuple(plan_points(node.pubs['/plan'].last)[-1]) == partial
    node.on_state(fake_ros.odometry(*partial, 0.0))
    assert tuple(plan_points(node.pubs['/plan'].last)[-1]) == GOAL


def plans_after_scans(node, *scans):
    before = len(node.pubs['/plan'].sent)
    for scan in scans:
        stamp = node.pose_history.stamps[-1] + .1
        node.on_state(fake_ros.stamped(fake_ros.odometry(*node.xy, 0.0), stamp))
        node.on_scan(fake_ros.stamped(scan, stamp))
    return len(node.pubs['/plan'].sent) - before


def test_a_box_far_ahead_seen_once_does_not_replan_but_seen_again_and_again_does(node):
    """replan_due() decides: 1.8 m ahead of the robot, further than the 1 m it looks at once.
    A cell needs two scans in a row to be marked, then two strikes in replan_due()."""
    start(node)
    nothing = fake_ros.scan(np.full(360, np.inf))
    assert plans_after_scans(node, box_ahead_scan(2.0), nothing) == 0
    assert node.strikes == 0                                  # it was gone the next time
    assert plans_after_scans(node, *[box_ahead_scan(2.0)] * 3) == 1
    assert np.abs(plan_points(node.pubs['/plan'].last)[:, 1] - 1.0).max() > 0.2   # now goes round


def test_a_box_within_a_metre_replans_once_it_is_marked(node):
    start(node)
    assert plans_after_scans(node, box_ahead_scan(1.0)) == 0  # one hit does not mark the cell
    assert plans_after_scans(node, box_ahead_scan(1.0)) == 1


def test_a_box_far_ahead_replans_once_the_robot_has_come_within_a_metre_of_it(node):
    start(node)
    assert plans_after_scans(node, box_ahead_scan(2.0)) == 0
    node.on_state(fake_ros.stamped(fake_ros.odometry(START[0] + 0.8, START[1], 0.0), .2))
    assert plans_after_scans(node, box_ahead_scan(1.2)) == 1  # the same box, 1.2 m ahead less 0.8 m


def test_the_simulators_stack_replans_on_exactly_the_same_scans_as_the_node(node):
    import stack
    box = lambda distance: box_ahead_scan(distance).ranges
    nothing = np.full(360, np.inf)
    scans = [box(2.0), nothing, box(2.0), box(2.0), box(2.0), nothing]
    sim = stack.Stack(GOAL)
    sim.on_fix((*START, 0.0), np.eye(3) * 1e-4)
    sim.on_grid(free_floor(), RES)
    start(node)
    for ranges in scans:
        before = sim.replans, len(node.pubs['/plan'].sent)
        sim.on_scan(ranges)
        plans_after_scans(node, fake_ros.scan(ranges))
        assert sim.replans - before[0] == len(node.pubs['/plan'].sent) - before[1]
    assert sim.replans == 1 + 1                               # the first plan, and the pair


def test_plan_goal_matches_path_stamp_and_invalid_click_revokes_it(node):
    start(node)
    goal = fake_ros.stamped(fake_ros.goal(*GOAL), 2.)
    node.on_goal(goal)
    original = node.pubs['/eye/plan_goal'].last
    assert (original.pose.position.x, original.pose.position.y) == GOAL
    assert original.header.stamp == node.pubs['/plan'].last.header.stamp
    assert (original.header.stamp.sec, original.header.stamp.nanosec) >= (2, 0)
    node.on_goal(fake_ros.stamped(fake_ros.goal(.5, .5), 1.))
    assert node.goal == GOAL
    invalid = fake_ros.goal(float('nan'), .5)
    node.on_goal(invalid)
    assert node.goal is None and not node.pubs['/plan'].last.poses
    node.on_goal(fake_ros.goal(*GOAL))
    assert node.goal == GOAL and node.pubs['/plan'].last.poses


def test_voice_goal_detours_around_new_obstacle(monkeypatch, tmp_path, node):
    """Real voice and navigation logic, with the ROS callbacks wired in process."""
    import json
    from reachy_voice.assistant import Assistant
    field = fake_ros.load('eye_bringup.field_map_node', monkeypatch,
                          {'drive': True, 'output_dir': str(tmp_path)}).FieldMapNode()
    goals = fake_ros.load('eye_perception.object_goal_node', monkeypatch).ObjectGoalNode()
    for receiver in (field, goals, node):
        receiver.on_state(fake_ros.odometry(*START, 0.0))
    node.on_grid(fake_ros.grid(free_floor(), RES))
    def detection(t):
        return fake_ros.String(data=json.dumps({'stamp': t, 'objects': [
            {'label': 'bottle', 'x': 2.8, 'y': 1., 'radius': .05, 'confidence': .9}]}))
    field.on_objects(detection(0))
    bot = Assistant(fake_ros.Msg(state=lambda: field.state(field.now()), drive=field.on_drive))
    assert bot.handle('Eve, go to the bottle') == 'Going to the bottle.'
    field.apply_requests()
    goals.on_target(field.drive_pub.last)
    for t in (1., 2., 3.):
        goals.on_objects(detection(t))
    field.on_goal_status(goals.status_pub.last)
    field.on_goal(goals.goal_pub.last)
    node.on_goal(goals.goal_pub.last)
    assert "spotted the bottle" in bot.tick()
    assert np.abs(plan_points(node.plan_pub.last)[:, 1] - 1.).max() < .05
    assert plans_after_scans(node, box_ahead_scan(1.), box_ahead_scan(1.)) == 1
    assert np.abs(plan_points(node.plan_pub.last)[:, 1] - 1.).max() > .2
    for _, text in node.logger.lines:
        field.on_navigation_log(fake_ros.Msg(name='planner_node', msg=text))
    assert 'obstacle' in bot.tick()
    assert bot.tick() is None
    field.on_navigation_log(fake_ros.Msg(name='controller_node', msg='eve:fix_pause'))
    assert 'Pausing' in bot.tick()
    assert bot.tick() is None
    field.on_navigation_log(fake_ros.Msg(name='controller_node', msg='eve:fix_clear'))
    field.on_plan(node.plan_pub.last)
    field.on_state(fake_ros.stamped(fake_ros.odometry(2.53, 1., 0.), 4.))
    assert bot.tick() == 'Almost there!'
    assert bot.tick() is None
    goals.on_state(fake_ros.odometry(2.63, 1., 0.))
    field.on_goal_status(goals.status_pub.last)
    assert bot.tick() == "I've reached the bottle."
    assert bot.tick() is None
