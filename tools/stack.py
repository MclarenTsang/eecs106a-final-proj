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
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _pkg in ('eye_sim', 'eye_control', 'eye_estimation', 'eye_planning', 'eye_bringup'):
    _path = os.path.join(ROOT, 'src', _pkg)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from eye_control.controllers import CONTROLLERS, Limits  # noqa: E402
from eye_control.recovery import Recovery  # noqa: E402
from eye_control.safety import (CommandLimiter, lidar_points, localization_scale,  # noqa: E402
                                scan_clearances, speed_scale)
from eye_estimation.ekf import PoseEKF, odom_delta  # noqa: E402
from eye_estimation.scan_match import match, occupied_points  # noqa: E402
from eye_planning.astar import replan_due  # noqa: E402
from eye_planning.costmap import (Grid, LidarMap, PoseHistory, build_cost, laser_pose,  # noqa: E402
                                  mark, marked, remember, unknown_cells)
from eye_planning.route import better, plan_route  # noqa: E402

CONTROL_PERIOD = 0.05              # 20 Hz, same as controller_node
SCAN_MATCHING = True              # default of Stack, run_sim and replay (ekf_node: params.yaml)
BETTER_ROUTE_PERIOD = 0.5          # s of stack time between looks for a better route (planner_node too)


class Stack:

    def __init__(self, goal, controller='pure_pursuit', robot_radius=0.105, margin=0.075,
                 use_lidar=True, recovery=True, limits=None, v_cruise=0.18,
                 stop_distance=0.20, slow_distance=0.50, scan_matching=SCAN_MATCHING,
                 ekf_inputs='full', laser=(0., 0., 0.), map_observer=None,
                 require_lidar_clearance=False, tight_margin=0.05, mark_lifetime=30.0):
        self.goal = None if goal is None else np.asarray(goal, dtype=float)   # None: no planning
        self.lim = limits or Limits()
        self.robot_radius, self.margin = robot_radius, margin
        self.tight_margin, self.mark_lifetime = tight_margin, mark_lifetime
        self.use_lidar = use_lidar
        self.require_lidar_clearance = require_lidar_clearance
        self.ekf_inputs = ekf_inputs               # 'full', 'odom' or 'camera': the ablation (C5)
        self.scan_matching = scan_matching and ekf_inputs == 'full'   # else a third input
        self.stop_distance, self.slow_distance = stop_distance, slow_distance
        self.laser = tuple(laser)
        self.history = PoseHistory()
        self.pending_scans = deque(maxlen=20)
        self.map_observer = map_observer
        self.map_stamp = -math.inf
        self.odom_stamp = self.scan_stamp = self.fix_stamp = None
        self.state_stamp = self.state_arrival = self.scan_arrival = None
        self.pose = self.cov = self.state_fix_stamp = None
        self.camera_stamps = set()

        self.ekf = PoseEKF()
        self.ctrl = CONTROLLERS[controller](v_cruise=v_cruise, limits=self.lim)
        self.limiter = CommandLimiter(self.lim)
        self.recovery = Recovery() if recovery else None

        self.prev_odom = None
        self.memory = self.grid = self.marks = self.blocked = self.cost = None
        self.cells = self.points = self.route = None
        self.unknown = None
        self.now = 0.0                             # latest odometry or control time, for mark fading
        self.route_checked = -math.inf             # stack time of the last look for a better route
        self.frontier_changed = False
        self.strikes = 0                           # updates in a row with the path blocked
        self.lidar = None                          # LidarMap, made with the first grid
        self.scan = None
        self.scale, self.rear = 1.0, math.inf
        self.replans = self.accepted = self.rejected = self.resets = 0
        self.scans_used = self.scans_gated = self.scans_unmatched = 0   # scan matching, per scan
        self.done = False

    # ekf_node -------------------------------------------------------------------------------

    @staticmethod
    def source_fresh(stamp, now, timeout):
        # Recordings use time relative to their first event, so zero and negative stamps are valid.
        return stamp is not None and now is not None and -0.05 <= now - stamp < timeout

    def on_odom(self, pose, stamp=None, *, arrival=None):
        now = stamp if arrival is None else arrival
        if (not np.isfinite(pose).all() or (stamp is not None and
                ((self.odom_stamp is not None and stamp <= self.odom_stamp) or
                 not self.source_fresh(stamp, now, 0.5)))):
            return False
        if self.prev_odom is not None and self.ekf.ready and self.ekf_inputs != 'camera':
            self.ekf.predict(odom_delta(self.prev_odom, pose), stamp)
        self.prev_odom = np.array(pose, dtype=float)
        self.odom_stamp = stamp
        if stamp is not None:
            self.now = max(self.now, stamp)
        if self.ekf.ready:
            self.pose, self.cov = self.ekf.x.copy(), self.ekf.P.copy()
            self.state_stamp, self.state_arrival = stamp, now
            if stamp is not None:
                self.history.add(stamp, self.pose)
                if self.fix_stamp is not None and self.fix_stamp <= stamp:
                    self.state_fix_stamp = self.fix_stamp
                self._process_pending_scans()
            if self._frontier_ready():
                self.replan()
            else:
                self._look_for_better_route()      # planner_node does this on every /state
        return True

    def on_fix(self, pose, cov, stamp=None, *, arrival=None):
        """Returns True if the fix was used, False if the gate threw it out."""
        cov = np.asarray(cov, dtype=float)
        if (not np.isfinite(pose).all() or cov.shape != (3, 3) or not np.isfinite(cov).all() or
                not np.allclose(cov, cov.T, rtol=1e-6, atol=1e-10) or np.linalg.eigvalsh(cov)[0] <= 0.0):
            return False
        if stamp is not None:
            now = stamp if arrival is None else arrival
            if not self.source_fresh(stamp, now, 1.0) or stamp in self.camera_stamps:
                return False
            if (self.ekf.ready and self.ekf_inputs == 'full' and arrival is not None and
                    (not self.source_fresh(self.odom_stamp, now, 0.5) or
                     stamp > self.odom_stamp + 0.05)):
                return False
            if self.ekf_inputs == 'camera' and self.fix_stamp is not None and stamp < self.fix_stamp:
                return False
            self.camera_stamps = {t for t in self.camera_stamps if now - t < 1.0}
            self.camera_stamps.add(stamp)
        if not self.ekf.ready:
            self.ekf.reset(pose, cov)
            self.fix_stamp = stamp
            if stamp is not None and (self.odom_stamp is None or stamp > self.odom_stamp):
                self.prev_odom = None
            if self.grid is not None:
                self.replan()                      # planner_node replans on the first pose
            return True
        if self.ekf_inputs == 'odom':
            return False                           # the first fix was the only one
        if self.ekf_inputs == 'camera':
            self.ekf.reset(pose, cov)              # nothing to fuse with: the fix is the state
            self.fix_stamp = stamp
            self.accepted += 1
            return True
        resets = self.ekf.resets
        if self.ekf.update(pose, cov, stamp):
            if stamp is not None:
                self.fix_stamp = stamp if self.fix_stamp is None else max(self.fix_stamp, stamp)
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
        blocked = self.blocked if self.unknown is None else self.blocked | self.unknown
        due, self.strikes = replan_due(self.grid, blocked, self.points, self.ekf.x[:2], self.strikes)
        if self._frontier_ready() or due:
            self.replan()
        else:
            self._look_for_better_route()

    def _frontier_ready(self):
        return (self.frontier_changed and self.points is not None and self.goal is not None and
                math.dist(self.ekf.x[:2], self.points[-1]) < 0.12 and
                math.dist(self.points[-1], self.goal) > 1e-9)

    def _build_cost(self):
        """The keep-out zone at the margin of the route being driven, so that replan_due checks the
        path against the zone it was planned on."""
        margin = self.margin if self.route is None or self.route.points is None else self.route.margin
        self.blocked, self.cost = build_cost(self.grid, self.robot_radius, margin,
                                             extra=marked(self.marks, self.now, self.mark_lifetime),
                                             lidar=self.lidar)
        unknown = unknown_cells(self.grid, self.lidar) if self.require_lidar_clearance else None
        self.frontier_changed |= self.require_lidar_clearance and not np.array_equal(self.unknown, unknown)
        self.unknown = unknown

    def replan(self):
        if self.goal is None or self.grid is None or not self.ekf.ready:
            return
        self._adopt(self._plan_route())

    def _plan_route(self):
        return plan_route(self.grid, self.ekf.x[:2], self.goal, robot_radius=self.robot_radius,
                          margin=self.margin, tight_margin=self.tight_margin,
                          extra=marked(self.marks, self.now, self.mark_lifetime),
                          lidar=self.lidar, unknown=self.unknown)

    def _adopt(self, route):
        self.route = route
        self.cells, self.points = route.cells, route.points
        self._build_cost()                         # the zone at the margin this route was planned on
        self.strikes, self.frontier_changed = 0, False
        self.route_checked = self.now
        self.ctrl.set_path(self.points)
        if self.recovery is not None:
            self.recovery.new_path()
        self.replans += 1

    def _look_for_better_route(self):
        """While the route is degraded (stops short of the goal or squeezes by at the tight margin),
        look again every BETTER_ROUTE_PERIOD s and switch when a better one has opened."""
        route = self.route
        if (route is None or route.points is None or self.goal is None or self.unknown is not None
                or (route.reaches_goal and route.margin >= self.margin)
                or self.now - self.route_checked < BETTER_ROUTE_PERIOD):
            return
        self.route_checked = self.now
        candidate = self._plan_route()
        if better(candidate, route):
            self._adopt(candidate)

    def on_replan_request(self, points):
        """controller_node's /replan_request: keep out of these LiDAR hits, then replan."""
        if self.grid is None or not self.ekf.ready:
            return
        if len(points):
            self.marks = mark(self.marks, self.grid, points, self.now)
            self._build_cost()
        self.replan()

    # controller_node ------------------------------------------------------------------------

    def on_scan(self, ranges, angle_min=0.0, angle_increment=None, range_min=0.12,
                range_max=3.5, stamp=None, *, arrival=None):
        if not self.use_lidar:
            return False
        if angle_increment is None and len(ranges):
            angle_increment = math.tau / len(ranges)
        now = stamp if arrival is None else arrival
        fresh = stamp is None or (self.source_fresh(stamp, now, 0.5) and
                                  (self.scan_stamp is None or stamp > self.scan_stamp))
        # A stale scan may still be mappable at an available pose, but cannot authorize motion or ICP.
        scan = (np.asarray(ranges, dtype=float), angle_min, angle_increment, range_min, range_max)
        if fresh:
            self.scan_stamp = stamp
            front, rear = scan_clearances(ranges, range_min=range_min, range_max=range_max,
                                          angle_min=angle_min, angle_increment=angle_increment,
                                          laser=self.laser, stop_distance=self.stop_distance)
            self.scan_arrival = now if front is not None else None
            self.scale = speed_scale(front or 0., self.stop_distance, self.slow_distance)
            self.rear = rear or 0.
            self.scan = scan if front is not None else None
        if (self.lidar is None or not len(ranges) or not angle_increment or
                not math.isfinite(angle_increment) or not math.isfinite(angle_min) or
                not 0.0 <= range_min < range_max < math.inf):
            return fresh
        # Match against earlier scans, then integrate this scan at its capture pose.
        if fresh and self.ekf.ready and self.scan_matching and (stamp is None or stamp > self.map_stamp):
            self._match_scan(ranges, angle_min, angle_increment, range_min, range_max, stamp)
        if stamp is not None and (not self.history.stamps or self.history.stamps[-1] < stamp):
            self.pending_scans.append((stamp, scan))
        else:
            self._map_scan(stamp, scan)
        return fresh

    def _process_pending_scans(self):
        scans = sorted(self.pending_scans, key=lambda item: item[0])
        self.pending_scans.clear()
        for stamp, scan in scans:
            if stamp > self.history.stamps[-1]:
                self.pending_scans.append((stamp, scan))
            else:
                self._map_scan(stamp, scan)

    def _map_scan(self, stamp, scan):
        if not self.ekf.ready:
            return
        pose = self.ekf.x if stamp is None else self.history.at(stamp)
        if pose is None or (stamp is not None and stamp <= self.map_stamp):
            return
        ranges, angle_min, increment, range_min, range_max = scan
        self.lidar.update(laser_pose(pose, self.laser), ranges, increment, range_min, range_max,
                          angle_min)
        if stamp is not None:
            self.map_stamp = stamp
            if self.map_observer is not None:
                self.map_observer(stamp, self.lidar)
        self._update_plan()

    def _match_scan(self, ranges, angle_min, angle_increment, range_min, range_max, stamp):
        """Match the scan to the LiDAR map as it was, before this scan is added, and fuse the result."""
        start = self.ekf.state_at(stamp)
        if start is None:
            return
        lidar = self.lidar
        pose, cov, _ = match(ranges, start[0], occupied_points(lidar.occupied(), lidar.resolution,
                                                               lidar.origin),
                             lidar.resolution, range_min, angle_min, angle_increment,
                             laser=self.laser, range_max=range_max)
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
        self.now = max(self.now, t)
        loc_scale = localization_scale(self.cov) if self.cov is not None else 0.0
        state_fresh = (self.source_fresh(self.state_stamp, t, 0.5) and
                       self.state_arrival is not None and -1e-9 <= t - self.state_arrival < 0.5)
        scan_fresh = (self.source_fresh(self.scan_stamp, t, 0.5) and
                      self.scan_arrival is not None and -1e-9 <= t - self.scan_arrival < 0.5)
        # Ablation modes deliberately remove absolute updates. Retain their sensor
        # choice; the normal full-stack mode has the hardware localization watchdog.
        fix_fresh = self.source_fresh(self.state_fix_stamp, t, 4.0)
        if self.ekf_inputs == 'odom' and self.cov is not None:
            loc_scale = 1.0
        if (self.ctrl.path is None or not state_fresh or (self.use_lidar and not scan_fresh)
                or not loc_scale or (self.ekf_inputs == 'full' and not fix_fresh)):
            self.limiter.reset()
            if self.recovery is not None:
                self.recovery.new_path()
            return 0., 0.
        v, w, done = self.ctrl.compute(self.pose, self.scale)
        if done and self.ctrl.path is not None:
            self.done = (self.goal is not None and math.dist(self.points[-1], self.goal) < 1e-6
                         and math.dist(self.pose[:2], self.goal) < self.lim.goal_tol)
            self.limiter.reset()
            return 0., 0.
        if self.recovery is not None and self.ctrl.path is not None:
            override, replan = self.recovery.step(t, self.pose, self.ctrl.progress,
                                                  self.scale, self.rear)
            if override is not None:
                v, w = override
            if replan:
                self.on_replan_request(self.blocking_points())
        return self.limiter(
            v * loc_scale, w * loc_scale, dt, forward_allowed=self.scale > 0.0,
            reverse_allowed=self.recovery is None or self.rear > self.recovery.p.rear_stop,
        )

    def blocking_points(self):
        """LiDAR hits in front of the robot, in W. What controller_node sends with a replan request."""
        if self.scan is None:
            return np.zeros((0, 2))
        ranges, angle_min, angle_increment, range_min, range_max = self.scan
        return lidar_points(ranges, self.pose, range_min=range_min, angle_min=angle_min,
                            angle_increment=angle_increment, range_max=range_max, laser=self.laser)
