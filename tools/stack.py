"""Every node's logic wired together in one process, the way sim.launch.py wires the ROS nodes.

    stack = Stack(goal=(2.7, 1.7))
    stack.on_odom(pose, stamp)          # /odom
    stack.on_fix(pose, cov, stamp)      # /eye/robot_fix
    stack.on_scan(ranges, stamp=t)      # /scan
    stack.on_grid(data, resolution)     # /eye/obstacle_grid
    cmd = stack.control(t)              # what controller_node would publish on /cmd_vel

tools/run_sim.py feeds it from the simulator and tools/replay.py from a recording.
It mirrors ekf_node, planner_node and controller_node: if you change the order
or the logic in a node, change it here too.
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _pkg in ('eye_sim', 'eye_control', 'eye_estimation', 'eye_planning'):
    _path = os.path.join(ROOT, 'src', _pkg)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from eye_control.controllers import CONTROLLERS, Limits  # noqa: E402
from eye_control.recovery import Recovery  # noqa: E402
from eye_control.safety import (CommandLimiter, clearance, forward_clearance,  # noqa: E402
                                lidar_points, speed_scale)
from eye_estimation.ekf import PoseEKF, odom_delta  # noqa: E402
from eye_estimation.scan_match import match, occupied_points  # noqa: E402
from eye_planning.astar import plan, replan_due  # noqa: E402
from eye_planning.costmap import Grid, LidarMap, build_cost, mark, remember  # noqa: E402

CONTROL_PERIOD = 0.05              # 20 Hz, same as controller_node
SCAN_MATCHING = True              # default of Stack, run_sim and replay (ekf_node: params.yaml)


class Stack:

    def __init__(self, goal, controller='pure_pursuit', robot_radius=0.105, margin=0.075,
                 use_lidar=True, recovery=True, limits=None, v_cruise=0.18,
                 stop_distance=0.20, slow_distance=0.50, scan_matching=SCAN_MATCHING,
                 ekf_inputs='full'):
        self.goal = None if goal is None else np.asarray(goal, dtype=float)   # None: no planning
        self.lim = limits or Limits()
        self.robot_radius, self.margin = robot_radius, margin
        self.use_lidar = use_lidar
        self.ekf_inputs = ekf_inputs               # 'full', 'odom' or 'camera': the ablation (C5)
        self.scan_matching = scan_matching and ekf_inputs == 'full'   # else a third input
        self.stop_distance, self.slow_distance = stop_distance, slow_distance

        self.ekf = PoseEKF()
        self.ctrl = CONTROLLERS[controller](v_cruise=v_cruise, limits=self.lim)
        self.limiter = CommandLimiter(self.lim)
        self.recovery = Recovery() if recovery else None

        self.prev_odom = None
        self.memory = self.grid = self.marks = self.blocked = self.cost = None
        self.cells = self.points = None
        self.strikes = 0                           # updates in a row with the path blocked
        self.lidar = None                          # LidarMap, made with the first grid
        self.scan = None
        self.scale, self.rear = 1.0, math.inf
        self.replans = self.accepted = self.rejected = self.resets = 0
        self.scans_used = self.scans_gated = self.scans_unmatched = 0   # scan matching, per scan
        self.done = False

    # ekf_node -------------------------------------------------------------------------------

    def on_odom(self, pose, stamp=None):
        if self.prev_odom is not None and self.ekf.ready and self.ekf_inputs != 'camera':
            self.ekf.predict(odom_delta(self.prev_odom, pose), stamp)
        self.prev_odom = np.array(pose, dtype=float)

    def on_fix(self, pose, cov, stamp=None):
        """Returns True if the fix was used, False if the gate threw it out."""
        if not self.ekf.ready:
            self.ekf.reset(pose, cov)
            if self.grid is not None:
                self.replan()                      # planner_node replans on the first pose
            return True
        if self.ekf_inputs == 'odom':
            return False                           # the first fix was the only one
        if self.ekf_inputs == 'camera':
            self.ekf.reset(pose, cov)              # nothing to fuse with: the fix is the state
            self.accepted += 1
            return True
        resets = self.ekf.resets
        if self.ekf.update(pose, cov, stamp):
            if self.ekf.resets > resets:
                self.resets += 1                   # the fix that made the filter reset
            else:
                self.accepted += 1
            return True
        self.rejected += 1
        return False

    # planner_node ---------------------------------------------------------------------------

    def on_grid(self, data, resolution, origin=(0.0, 0.0)):
        self.memory = remember(self.memory, np.asarray(data, dtype=np.int8))
        self.grid = Grid(self.memory, resolution, tuple(origin))
        if self.use_lidar and (self.lidar is None or self.lidar.shape != self.memory.shape):
            self.lidar = LidarMap(self.memory.shape, resolution, origin)
        self._update_plan()

    def _update_plan(self):
        self._build_cost()
        if not self.ekf.ready:
            return
        if self.cells is None:
            self.replan()
            return
        due, self.strikes = replan_due(self.grid, self.blocked, self.points, self.ekf.x[:2],
                                       self.strikes)
        if due:
            self.replan()

    def _build_cost(self):
        self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                             extra=self.marks, lidar=self.lidar)

    def replan(self):
        if self.goal is None:
            return
        self.cells, self.points = plan(self.grid, self.blocked, self.cost, self.ekf.x[:2], self.goal)
        self.strikes = 0
        self.ctrl.set_path(self.points)
        if self.recovery is not None:
            self.recovery.new_path()
        self.replans += 1

    def on_replan_request(self, points):
        """controller_node's /replan_request: keep out of these LiDAR hits, then replan."""
        if self.grid is None or not self.ekf.ready:
            return
        if len(points):
            self.marks = mark(self.marks, self.grid, points)
            self._build_cost()
        self.replan()

    # controller_node ------------------------------------------------------------------------

    def on_scan(self, ranges, angle_min=0.0, angle_increment=None, range_min=0.12,
                range_max=3.5, stamp=None):
        self.scan = (np.asarray(ranges, dtype=float), angle_min, angle_increment, range_min)
        if self.use_lidar:
            front = forward_clearance(ranges, range_min=range_min, angle_min=angle_min,
                                      angle_increment=angle_increment)
            self.scale = speed_scale(front, self.stop_distance, self.slow_distance)
            self.rear = clearance(ranges, math.pi, range_min=range_min, angle_min=angle_min,
                                  angle_increment=angle_increment)
            if self.lidar is not None and self.ekf.ready:          # planner_node's /scan
                if self.scan_matching:                             # ekf_node's /scan: match first,
                    self._match_scan(ranges, angle_min, angle_increment, range_min, stamp)
                self.lidar.update(self.ekf.x, ranges, angle_increment or 2 * math.pi / len(ranges),
                                  range_min, range_max, angle_min)
                self._update_plan()

    def _match_scan(self, ranges, angle_min, angle_increment, range_min, stamp):
        """Match the scan to the LiDAR map as it was, before this scan is added, and fuse the result."""
        start = self.ekf.state_at(stamp)
        if start is None:
            return
        lidar = self.lidar
        pose, cov, _ = match(ranges, start[0], occupied_points(lidar.occupied(), lidar.resolution,
                                                               lidar.origin),
                             lidar.resolution, range_min, angle_min, angle_increment)
        if pose is None:
            self.scans_unmatched += 1
        elif self.ekf.update(pose, cov, stamp, allow_reset=False):
            self.scans_used += 1
        else:
            self.scans_gated += 1

    def control(self, t, dt=CONTROL_PERIOD):
        """One controller tick. Returns (v, w), or None before the first pose."""
        if not self.ekf.ready:
            return None
        v, w, done = self.ctrl.compute(self.ekf.x, self.scale)
        if done and self.ctrl.path is not None:
            self.done = True
            return self.limiter(0.0, 0.0, dt)
        if self.recovery is not None and self.ctrl.path is not None:
            override, replan = self.recovery.step(t, self.ekf.x, self.ctrl.progress,
                                                  self.scale, self.rear)
            if override is not None:
                v, w = override
            if replan:
                self.on_replan_request(self.blocking_points())
        return self.limiter(v, w, dt)

    def blocking_points(self):
        """LiDAR hits in front of the robot, in W. What controller_node sends with a replan request."""
        if self.scan is None:
            return np.zeros((0, 2))
        ranges, angle_min, angle_increment, range_min = self.scan
        return lidar_points(ranges, self.ekf.x, range_min=range_min, angle_min=angle_min,
                            angle_increment=angle_increment)
