"""The voice mission as a state machine: command in, spoken report out. Pure Python, no ROS.

Run `step(Inputs) -> Outputs` once per tick. The rehearsal node publishes the
goal, pan and report on isolated voice topics. Pass `command` only on the tick
it arrives so the mission does not restart when it returns to IDLE.

An object Reachy has already seen (object_memory) comes with the command as `remembered`:
the mission skips the turn and the scan and drives to it straight away.

Mission(choose=...) picks where to stop next to the target. It is called with (target, pose)
and returns an (x, y), or None when no spot beside the target can be reached. The node passes
eye_planning.approach.choose_approach on the planner's costmap; without one the mission uses
approach_point, APPROACH metres from the target on the line toward the robot.
"""
import math
from dataclasses import dataclass
from enum import Enum

from eye_estimation.head_tracker import search_pan

APPROACH = 0.30        # m, how far from the target the robot stops
ARRIVE_TOL = 0.10      # m, robot this close to the approach point counts as arrived
RANGE_TOL = 0.10       # m, LiDAR range may differ this much from the expected distance
TURN_TIME = 1.5        # s, head turn toward the speaker
SCAN_TIMEOUT = 12.0    # s, one full sweep (head_tracker.search_pan period), then give up
PLAN_WAIT = 0.5        # s, give the planner this long to answer a new goal before "no route"
CONFIRM_TIMEOUT = 2.0  # s, wait this long for a LiDAR range that matches


class State(Enum):
    IDLE = 'IDLE'
    TURN_TO_SPEAKER = 'TURN_TO_SPEAKER'
    SCAN = 'SCAN'
    DRIVE = 'DRIVE'
    CONFIRM = 'CONFIRM'
    REPORT = 'REPORT'
    NOT_FOUND = 'NOT_FOUND'


@dataclass
class Inputs:
    t: float                       # s
    command: str = None            # target name from the command parser
    sound_pan: float = None        # rad, head pan toward the speaker
    target: tuple = None           # (x, y) in W once the eye has found it
    pose: tuple = (0.0, 0.0, 0.0)  # robot (x, y, yaw) in W (yaw is not used yet)
    lidar_range: float = None      # m, LiDAR range toward the target
    path_empty: bool = False       # the planner's path for the current goal has no points
    target_ambiguous: bool = False  # the camera saw multiple credible matches
    remembered: tuple = None       # (x, y) in W of a named object already seen, with `command`
    target_confirmed: bool = False  # the camera still sees a tagged target where it was


@dataclass
class Outputs:
    goal: tuple = None             # (x, y) for the planner, while driving
    pan: float = None              # rad head pan; None when the mission is not holding the head
    say: str = None


class Mission:

    def __init__(self, choose=None):
        self.choose = choose or (lambda target, pose: approach_point(target, pose))
        self.state = State.IDLE
        self.since = 0.0           # time the current state began
        self.name = self.sound = self.target = self.approach = None
        self._say = None

    def step(self, i):
        self._transition(i)
        goal = pan = None
        if self.state is State.TURN_TO_SPEAKER:
            pan = self.sound
        elif self.state is State.SCAN:
            pan = search_pan(i.t - self.since)
        elif self.state is State.DRIVE:
            goal = self.approach
        say, self._say = self._say, None
        return Outputs(goal, pan, say)

    def _go(self, state, t, say=None):
        self.state, self.since, self._say = state, t, say

    def _transition(self, i):
        age = i.t - self.since
        s = self.state
        if s is State.IDLE and i.command is not None:
            self.name, self.sound, self.target = i.command, i.sound_pan, None
            if i.remembered is not None:
                self._drive_to(i.remembered, i)
            else:
                self._go(State.TURN_TO_SPEAKER if i.sound_pan is not None else State.SCAN, i.t)
        elif s is State.TURN_TO_SPEAKER and age >= TURN_TIME:
            self._go(State.SCAN, i.t)
        elif s is State.SCAN:
            if i.target_ambiguous:
                self._go(State.NOT_FOUND, i.t, f'I saw more than one match for the {self.name}.')
            elif i.target is not None:
                self._drive_to(i.target, i)
            elif age >= SCAN_TIMEOUT:
                self._go(State.NOT_FOUND, i.t, f'I could not find the {self.name}.')
        elif s is State.DRIVE:
            if math.dist(i.pose[:2], self.approach) <= ARRIVE_TOL:
                self._go(State.CONFIRM, i.t)
            elif i.path_empty and age >= PLAN_WAIT:
                self._go(State.REPORT, i.t, f'I found the {self.name}, but there is no route to it.')
        elif s is State.CONFIRM:
            expected = math.dist(i.pose[:2], self.target)
            if i.target_confirmed or (i.lidar_range is not None and
                                      abs(i.lidar_range - expected) <= RANGE_TOL):
                self._go(State.REPORT, i.t, f'I am at the {self.name}.')
            elif age >= CONFIRM_TIMEOUT:
                self._go(State.REPORT, i.t, f'I went to the {self.name}, but could not confirm it.')
        elif s in (State.REPORT, State.NOT_FOUND):
            self._go(State.IDLE, i.t)

    def _drive_to(self, target, i):
        self.target = tuple(target)
        self.approach = self.choose(self.target, i.pose)
        if self.approach is None:
            self._go(State.REPORT, i.t, f'I found the {self.name}, but there is no route to it.')
        else:
            self.approach = tuple(self.approach)
            self._go(State.DRIVE, i.t)


def approach_point(target, robot_xy):
    """APPROACH metres from the target, on the line toward the robot."""
    dx, dy = robot_xy[0] - target[0], robot_xy[1] - target[1]
    d = math.hypot(dx, dy) or 1.0              # robot on the target: any side will do
    return (target[0] + APPROACH * dx / d, target[1] + APPROACH * dy / d)
