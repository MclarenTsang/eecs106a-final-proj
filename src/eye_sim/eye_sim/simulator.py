"""The simulator: one object you step. Pure numpy, no ROS.

    sim = Simulator(SimConfig.from_dict(SCENARIOS['realistic']), seed=0)
    out = sim.step((v, w))      # advances cfg.dt seconds

`out` carries whatever sensor data became available during that step. The ROS
node (sim_node.py) and the no-ROS runner (tools/run_sim.py) are both thin
loops around this.
"""
from dataclasses import dataclass, field

import numpy as np

from eye_sim.robot import Robot, RobotParams
from eye_sim.sensors import Eye, EyeParams, Fix, LidarParams, ObstacleGrid, lidar_scan
from eye_sim.world import Box, World


@dataclass
class SimConfig:
    arena: tuple = (3.0, 2.0)
    walls: bool = True
    boxes: list = field(default_factory=list)
    start: tuple = (0.3, 0.3, 0.0)
    goal: tuple = (2.7, 1.7)
    robot: RobotParams = field(default_factory=RobotParams)
    lidar: LidarParams = field(default_factory=LidarParams)
    eye: EyeParams = field(default_factory=EyeParams)
    dt: float = 0.02
    odom_rate: float = 30.0
    # Timed changes, e.g. {'t': 8.0, 'move_box': ('b2', 1.5, 1.0)} or {'t': 6.0, 'blackout': 3.0}
    events: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        return cls(
            arena=tuple(d.get('arena', cls.arena)),
            walls=d.get('walls', True),
            boxes=[Box(**b) for b in d.get('boxes', [])],
            start=tuple(d.get('start', cls.start)),
            goal=tuple(d.get('goal', cls.goal)),
            robot=RobotParams(**d.get('robot', {})),
            lidar=LidarParams(**d.get('lidar', {})),
            eye=EyeParams(**d.get('eye', {})),
            dt=d.get('dt', cls.dt),
            odom_rate=d.get('odom_rate', cls.odom_rate),
            events=[dict(e) for e in d.get('events', [])],
        )


@dataclass
class Odom:
    stamp: float
    pose: np.ndarray               # (x, y, theta) in the odom frame
    v: float
    w: float


@dataclass
class Scan:
    stamp: float
    ranges: np.ndarray             # beam i is at angle i * 2 pi / n in the robot frame


@dataclass
class SimOutput:
    t: float
    truth: np.ndarray              # true (x, y, theta) in W. For plots and scoring only.
    pan: float                     # head direction relative to Reachy's facing
    collided: bool
    odom: Odom = None
    scan: Scan = None
    fixes: list = field(default_factory=list)     # Fix objects arriving this step
    grid: ObstacleGrid = None


class Simulator:

    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.world = World(cfg.arena[0], cfg.arena[1], cfg.boxes, cfg.walls)
        self.robot = Robot(cfg.robot, cfg.start, self.rng)
        self.eye = Eye(cfg.eye, self.world, self.rng)
        self.t = 0.0
        self._cmd = (0.0, 0.0)
        self._cmd_time = -np.inf
        self._events = sorted(cfg.events, key=lambda e: e['t'])
        self._next = {'odom': 0.0, 'scan': 0.0, 'fix': 0.0, 'grid': 0.0}

    def _due(self, name, rate):
        if self.t + 1e-9 < self._next[name]:
            return False
        self._next[name] += 1.0 / rate
        return True

    def _run_events(self):
        while self._events and self._events[0]['t'] <= self.t:
            event = self._events.pop(0)
            if 'move_box' in event:
                self.world.move_box(*event['move_box'])
            if 'blackout' in event:
                self.eye.blackout(self.t, event['blackout'])

    def step(self, cmd=None):
        """Advance one dt. `cmd` is (v, w); pass None to mean 'no new command arrived'."""
        cfg = self.cfg
        if cmd is not None:
            self._cmd = (float(cmd[0]), float(cmd[1]))
            self._cmd_time = self.t
        v, w = self._cmd
        if self.t - self._cmd_time > cfg.robot.cmd_timeout:
            v, w = 0.0, 0.0

        self._run_events()
        self.robot.step(v, w, cfg.dt, self.world)
        self.eye.step(cfg.dt, self.robot.pose)
        self.t += cfg.dt

        out = SimOutput(self.t, self.robot.pose.copy(), self.eye.pan, self.robot.collided)
        if self._due('odom', cfg.odom_rate):
            out.odom = Odom(self.t, self.robot.odom.copy(), self.robot.odom_v, self.robot.odom_w)
        if self._due('scan', cfg.lidar.rate):
            out.scan = Scan(self.t, lidar_scan(self.world, self.robot.pose, cfg.lidar, self.rng))
        if self._due('fix', cfg.eye.rate):
            self.eye.capture_fix(self.t, self.robot.pose)
        if self._due('grid', cfg.eye.grid_rate):
            self.eye.capture_grid(self.t)
        for item in self.eye.arrivals(self.t):
            if isinstance(item, Fix):
                out.fixes.append(item)
            else:
                out.grid = item
        return out
