"""The mission state machine driving the real stack in the simulator, to a fixed fake target.

No camera sees the target and no LiDAR beam hits it (it is a point, not a box), so the test
supplies both: the target position once the 'scan' has run a while, and the LiDAR range
as the true distance to it. What it checks is the state machine and the drive it commands.
"""
import math

import numpy as np
import pytest

import run_sim
from eye_mission.mission import Inputs, Mission, State
from eye_sim.simulator import Simulator
from stack import CONTROL_PERIOD, Stack

TARGET = (2.5, 1.5)            # open floor in 'realistic', clear of every box
COMMAND_AT = 1.0               # s, a person speaks
TARGET_SEEN_AT = 4.0           # s, the eye "finds" the target (during SCAN)
TIMEOUT = 90.0


def run_mission(seed):
    cfg = run_sim.build_config('realistic')
    sim = Simulator(cfg, seed)
    stack = Stack(None, robot_radius=cfg.robot.radius)      # no goal until the mission sends one
    mission = Mission()
    states, goals, said, next_control, cmd = [State.IDLE], [], [], 0.0, None

    while sim.t < TIMEOUT:
        out = sim.step(cmd)
        cmd = None
        if out.odom is not None:
            stack.on_odom(out.odom.pose, out.odom.stamp)
        for fix in out.fixes:
            stack.on_fix(fix.pose, fix.cov, fix.stamp)
        if out.scan is not None:
            stack.on_scan(out.scan.ranges, range_min=cfg.lidar.range_min)
        if out.grid is not None:
            stack.on_grid(out.grid.data, out.grid.resolution, out.grid.origin)

        if stack.ekf.ready and sim.t >= next_control:
            next_control += CONTROL_PERIOD
            pose = tuple(stack.ekf.x)
            spoke = sim.t >= COMMAND_AT and State.TURN_TO_SPEAKER not in states
            result = mission.step(Inputs(
                sim.t, command='red box' if spoke else None, sound_pan=0.5 if spoke else None,
                target=TARGET if sim.t >= TARGET_SEEN_AT else None, pose=pose,
                lidar_range=math.dist(out.truth[:2], TARGET),
                path_empty=not stack.points))
            if mission.state is not states[-1]:
                states.append(mission.state)
            if result.say:
                said.append(result.say)
            if result.goal is not None and (stack.goal is None or tuple(stack.goal) != result.goal):
                goals.append(result.goal)
                stack.goal = np.array(result.goal)          # what planner_node does with /goal
                stack.replan()
            cmd = stack.control(sim.t)
            if len(states) > 1 and mission.state is State.IDLE:
                break
    return sim, out, states, goals, said


@pytest.mark.parametrize('seed', range(10))
def test_mission_drives_to_the_approach_point_and_reports(seed):
    sim, out, states, goals, said = run_mission(seed)

    start = np.array(sim.cfg.start[:2])
    toward_start = (start - TARGET) / np.hypot(*(start - TARGET))
    approach = np.array(TARGET) + 0.3 * toward_start
    final = float(np.hypot(*(out.truth[:2] - approach)))

    assert states == [State.IDLE, State.TURN_TO_SPEAKER, State.SCAN, State.DRIVE,
                      State.CONFIRM, State.REPORT, State.IDLE]
    # one goal, built from the EKF estimate of the start, so allow its start-up error
    assert goals == [pytest.approx(tuple(approach), abs=0.03)]
    assert said == ['I am at the red box.']
    assert not sim.robot.collided
    assert final < run_sim.SUCCESS_RADIUS, f'seed {seed}: {100 * final:.1f} cm from the approach point'
