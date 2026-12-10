"""Closed loop in the simulator: "go to the red box", a box Reachy has already seen.

The Realistic layout plus box 21 ("red box", 30 x 15 cm) with its long side toward the robot's
start. The simulated eye maps it like the other boxes. The mission gets it from memory, the
stack blocks its footprint, choose_approach picks where to stop, and the real EKF, planner and
controller drive there. The camera confirms arrival, as perception would with the tag in view.
"""
import math

import numpy as np
import pytest

import run_sim
from eye_mission.mission import Inputs, Mission, State, approach_point
from eye_planning.approach import choose_approach
from eye_planning.astar import plan
from eye_planning.costmap import OCCUPIED, fill_polygon
from eye_sim.simulator import Simulator
from eye_sim.world import Box
from stack import CONTROL_PERIOD, Stack

RED = Box(name='red box', cx=2.6, cy=1.3, w=0.30, h=0.15, height=0.15)
FOOTPRINT = [(RED.cx - RED.w / 2, RED.cy - RED.h / 2), (RED.cx + RED.w / 2, RED.cy - RED.h / 2),
             (RED.cx + RED.w / 2, RED.cy + RED.h / 2), (RED.cx - RED.w / 2, RED.cy + RED.h / 2)]


def go_to(seed):
    cfg = run_sim.build_config('realistic')
    cfg.boxes.append(RED)
    sim = Simulator(cfg, seed)
    nav = Stack(None, robot_radius=cfg.robot.radius)
    target = (RED.cx, RED.cy)

    def choose(target, pose):
        nav.marks = fill_polygon(nav.grid, FOOTPRINT)       # planner_node.on_target
        nav._build_cost()
        return choose_approach(nav.grid, nav.blocked, nav.cost, pose[:2], target, FOOTPRINT,
                               occupied=nav.grid.data == OCCUPIED)

    mission = Mission(choose=choose)
    states, reports, goal, old = [State.IDLE], [], None, None
    started, next_control, reported_at = False, 0.0, None
    command = None
    out = None
    # As on the robot, the report does not take the goal away: the controller finishes the
    # approach and holds there. Run on for a few seconds after the report to see where it stops.
    while sim.t < 60.0 and (reported_at is None or sim.t < reported_at + 4.0):
        out = sim.step(command)
        command = None
        if out.odom is not None:
            nav.on_odom(out.odom.pose, out.odom.stamp, arrival=out.t)
        for fix in out.fixes:
            nav.on_fix(fix.pose, fix.cov, fix.stamp, arrival=out.t)
        if out.scan is not None:
            nav.on_scan(out.scan.ranges, range_min=cfg.lidar.range_min,
                        range_max=cfg.lidar.range_max, stamp=out.scan.stamp, arrival=out.t)
        if out.grid is not None:
            nav.on_grid(out.grid.data, out.grid.resolution, out.grid.origin)
        if not nav.ekf.ready or nav.grid is None or sim.t < next_control:
            continue
        next_control = sim.t + CONTROL_PERIOD
        pose = tuple(nav.ekf.x)
        ask = not started and sim.t >= 1.0
        if ask:
            old = approach_point(target, pose)
        started |= ask
        result = mission.step(Inputs(sim.t, command='red box' if ask else None,
                                     remembered=target if ask else None, pose=pose,
                                     path_empty=not nav.points,
                                     target_confirmed=mission.state is State.CONFIRM))
        if mission.state != states[-1]:
            states.append(mission.state)
        if result.goal is not None and goal is None:
            goal = result.goal
            nav.goal = np.array(goal)
            nav.replan()
        if result.say:
            reports.append(result.say)
            reported_at = sim.t
        command = nav.control(sim.t)
    return dict(states=states, reports=reports, goal=goal, old=old, nav=nav,
                truth=tuple(out.truth), collided=sim.robot.collided)


@pytest.mark.parametrize('seed', range(3))
def test_drives_around_the_boxes_to_a_seen_box_and_stops_beside_it(seed):
    result = go_to(seed)
    nav = result['nav']
    # The old rule's goal is inside the blocked zone: A* refuses it.
    assert plan(nav.grid, nav.blocked, nav.cost, (0.3, 0.3), result['old']) == (None, None)
    assert result['states'] == [State.IDLE, State.DRIVE, State.CONFIRM, State.REPORT, State.IDLE]
    assert result['reports'] == ['I am at the red box.']
    assert not result['collided']
    assert math.dist(result['truth'][:2], result['goal']) < 0.05
    # Beside the box: clear of it, and within the standoff band of its centre.
    x, y = result['truth'][:2]
    assert not (2.45 <= x <= 2.75 and 1.225 <= y <= 1.375)
    assert math.dist((x, y), (RED.cx, RED.cy)) < 0.30 + 0.30 + run_sim.SUCCESS_RADIUS
