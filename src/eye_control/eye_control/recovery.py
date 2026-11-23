"""Getting unstuck. Pure Python, no ROS.

The LiDAR stop (safety.py) keeps the robot from driving into something the
map does not show. On its own that leaves the robot parked in front of it for
ever. This watches for that, backs away a little, and asks the planner for a
new path that keeps out of what the LiDAR saw (SPEC 6.6).

    rec = Recovery()
    cmd, replan = rec.step(t, pose, progress, scale, rear_clearance)
    # cmd is None: track the path as usual. Otherwise send cmd = (v, w).
    # replan is True once, when the robot has backed off: send a replan request.
    rec.new_path()   # call whenever a new path arrives

`progress` is how far along the path the tracker has got (tracker.progress).
"""
import math
from dataclasses import dataclass

TRACKING, BACKING, WAITING = 'tracking', 'backing', 'waiting'


@dataclass
class RecoveryParams:
    stuck_time: float = 3.0        # s with something ahead and no progress before backing off
    min_progress: float = 0.05     # m along the path that counts as progress
    back_distance: float = 0.15    # m to back away
    back_speed: float = 0.08       # m/s while backing (also capped by Limits.v_reverse)
    back_timeout: float = 4.0      # s, give up backing if the wheels do not get us there
    rear_stop: float = 0.20        # m, stop backing if the LiDAR sees this close behind
    wait_timeout: float = 2.0      # s to wait for a new path before trying the old one again


class Recovery:

    def __init__(self, params=None):
        self.p = params or RecoveryParams()
        self.state = TRACKING
        self.count = 0             # recoveries so far, for logs and tests
        self._ref = None           # (t, progress) when progress last moved
        self._since = 0.0          # when the current backing / waiting started
        self._start = None         # pose where backing started

    def new_path(self):
        """A new path arrived: whatever we were doing, start tracking it."""
        self.state = TRACKING
        self._ref = None

    def step(self, t, pose, progress, scale, rear_clearance=math.inf):
        p = self.p
        if self.state == TRACKING:
            moving = self._ref is not None and progress > self._ref[1] + p.min_progress
            if self._ref is None or moving or scale >= 1.0:
                # Nothing ahead, or still getting somewhere: not stuck.
                self._ref = (t, progress)
                return None, False
            if t - self._ref[0] < p.stuck_time:
                return None, False
            self.state, self._since, self._start = BACKING, t, (pose[0], pose[1])
            self.count += 1

        if self.state == BACKING:
            backed = math.hypot(pose[0] - self._start[0], pose[1] - self._start[1])
            if (backed < p.back_distance and rear_clearance > p.rear_stop
                    and t - self._since < p.back_timeout):
                return (-p.back_speed, 0.0), False
            self.state, self._since = WAITING, t
            return (0.0, 0.0), True

        # WAITING for the planner. new_path() ends this early.
        if t - self._since < p.wait_timeout:
            return (0.0, 0.0), False
        self.state, self._ref = TRACKING, None
        return None, False
