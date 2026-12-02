"""Path tracking for a unicycle. Pure numpy, no ROS.

Two controllers with the same interface, so they can be swapped and compared:

    ctrl = PurePursuit()              # or FeedbackLinearization()
    ctrl.set_path(points)             # (N, 2) in W, from the planner
    v, w, done = ctrl.compute(pose, speed_scale)

`pose` is (x, y, theta) in W. `speed_scale` in [0, 1] comes from safety.py.
FeedbackLinearization is the Lab 8 point-offset controller, changed to follow
a path by progress instead of by time so it survives slowdowns and replans.
"""
import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Limits:
    """What the controller may ask of the base. TurtleBot3 Burger spec, minus headroom.

    TODO(A1): replace v_max, w_max, a_max and alpha_max with the measured values
    (docs/setup.md, "Measured numbers"), here and in eye_bringup/config/params.yaml.
    """
    v_max: float = 0.20            # m/s. Burger tops out at 0.22; leave headroom.
    w_max: float = 2.0             # rad/s
    a_max: float = 0.8             # m/s^2, largest change of v per second (safety.CommandLimiter)
    alpha_max: float = 5.0         # rad/s^2, same for w
    v_reverse: float = 0.08        # m/s, fastest backing up. Only recovery reverses.
    v_min: float = 0.04            # floor so the robot does not stall short of the goal
    decel: float = 0.3             # m/s^2, used to slow down into the goal
    goal_tol: float = 0.03         # m


class Path:
    """A polyline you can index by distance travelled along it."""

    def __init__(self, points):
        self.pts = np.atleast_2d(np.asarray(points, dtype=float))
        seg = np.diff(self.pts, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.s[-1])

    def point(self, s):
        s = min(max(s, 0.0), self.length)
        return np.array([np.interp(s, self.s, self.pts[:, 0]),
                         np.interp(s, self.s, self.pts[:, 1])])

    def tangent(self, s):
        if len(self.pts) < 2:
            return np.array([1.0, 0.0])
        i = int(np.clip(np.searchsorted(self.s, s, side='right') - 1, 0, len(self.seg_len) - 1))
        while self.seg_len[i] < 1e-9 and i < len(self.seg_len) - 1:
            i += 1
        d = self.pts[i + 1] - self.pts[i]
        return d / max(np.hypot(*d), 1e-9)

    def project(self, p, s_prev=0.0, back=0.2, ahead=1.0):
        """Distance along the path of the point closest to p.

        Only looks near s_prev, so progress cannot jump to a far part of the
        path that happens to pass close by.
        """
        if len(self.pts) < 2:
            return 0.0
        a, b = self.pts[:-1], self.pts[1:]
        ab = b - a
        t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.maximum(self.seg_len ** 2, 1e-12), 0.0, 1.0)
        dist = np.hypot(*(a + t[:, None] * ab - p).T)
        near = (self.s[1:] >= s_prev - back) & (self.s[:-1] <= s_prev + ahead)
        dist = np.where(near, dist, np.inf)
        i = int(np.argmin(dist))
        return float(self.s[i] + t[i] * self.seg_len[i])


class _Tracker:

    def __init__(self, v_cruise=0.18, limits=None):
        self.v_cruise = v_cruise
        self.lim = limits or Limits()
        self.path = None
        self.progress = 0.0

    def set_path(self, points):
        self.path = Path(points) if points is not None and len(points) else None
        self.progress = 0.0

    def _cruise(self, remaining, speed_scale):
        """Cruise speed, ramped down near the goal and scaled by the LiDAR safety factor."""
        v = min(self.v_cruise, math.sqrt(2.0 * self.lim.decel * max(remaining, 0.0)))
        return max(v, self.lim.v_min) * speed_scale

    def _clip(self, v, w):
        return (float(np.clip(v, 0.0, self.lim.v_max)),
                float(np.clip(w, -self.lim.w_max, self.lim.w_max)))


class PurePursuit(_Tracker):
    """Steer along the arc that passes through a point `lookahead` metres down the path."""

    def __init__(self, lookahead=0.25, turn_in_place=1.0, **kw):
        super().__init__(**kw)
        self.lookahead = lookahead
        self.turn_in_place = turn_in_place      # rad of heading error above which it stops and turns

    def compute(self, pose, speed_scale=1.0):
        if self.path is None:
            return 0.0, 0.0, True
        p, th = np.asarray(pose[:2], dtype=float), pose[2]
        if np.hypot(*(self.path.pts[-1] - p)) < self.lim.goal_tol:
            return 0.0, 0.0, True

        self.progress = self.path.project(p, self.progress)
        target = self.path.point(self.progress + self.lookahead)
        dx, dy = target - p
        ex = math.cos(th) * dx + math.sin(th) * dy       # target in the robot frame
        ey = -math.sin(th) * dx + math.cos(th) * dy
        heading_err = math.atan2(ey, ex)

        if abs(heading_err) > self.turn_in_place or speed_scale <= 0.0:
            return (*self._clip(0.0, 2.0 * heading_err), False)

        curvature = 2.0 * ey / max(ex * ex + ey * ey, 1e-9)
        v = self._cruise(self.path.length - self.progress, speed_scale)
        v = min(v, self.lim.w_max / max(abs(curvature), 1e-9))
        return (*self._clip(v, v * curvature), False)


class FeedbackLinearization(_Tracker):
    """Control a point `eps` ahead of the axle, which can be commanded like a point mass.

        [v]   [  cos th       sin th    ]
        [w] = [ -sin th/eps   cos th/eps ] (p_ref_dot + k (p_ref - p))
    """

    def __init__(self, eps=0.10, k=1.5, **kw):
        super().__init__(**kw)
        self.eps = eps
        self.k = k

    def set_path(self, points):
        super().set_path(points)
        self.goal = self.path.pts[-1] if self.path is not None else None
        self.finishing = False
        if self.path is not None and len(self.path.pts) >= 2:
            # Extend by eps so the axle, not the controlled point, ends on the goal.
            end = self.path.pts[-1] + self.eps * self.path.tangent(self.path.length)
            self.path = Path(np.vstack([self.path.pts, end]))

    def compute(self, pose, speed_scale=1.0):
        if self.path is None:
            return 0.0, 0.0, True
        th = pose[2]
        heading = np.array([math.cos(th), math.sin(th)])
        p = np.asarray(pose[:2], dtype=float)
        goal_error = self.goal - p
        goal_distance = np.hypot(*goal_error)
        if goal_distance < self.lim.goal_tol:
            return 0.0, 0.0, True
        c = p + self.eps * heading                                   # controlled point
        if self.finishing or np.hypot(*(self.path.pts[-1] - c)) < self.lim.goal_tol:
            # The controlled point reached its endpoint at an angle. Finish with the axle.
            self.finishing = True
            error = wrap(math.atan2(goal_error[1], goal_error[0]) - th)
            v = self._cruise(goal_distance, speed_scale) if abs(error) < 1.0 else 0.0
            return (*self._clip(v, 2.0 * error), False)

        self.progress = self.path.project(c, self.progress)
        p_ref = self.path.point(self.progress)
        v_ref = self._cruise(self.path.length - self.progress, max(speed_scale, 0.0))
        u = v_ref * self.path.tangent(self.progress) + self.k * (p_ref - c)

        if speed_scale <= 0.0:
            # Blocked: do not advance, turn toward where the path wants to go.
            want = self.path.tangent(self.progress) + self.k * (p_ref - c)
            return (*self._clip(0.0, 2.0 * wrap(math.atan2(want[1], want[0]) - th)), False)

        v = heading[0] * u[0] + heading[1] * u[1]
        if v < 0.0:
            # The point wants to go backwards. The robot may not reverse, and facing
            # exactly away is a dead spot for the law below, so turn on the spot first.
            return (*self._clip(0.0, 2.0 * wrap(math.atan2(u[1], u[0]) - th)), False)
        w = (-heading[1] * u[0] + heading[0] * u[1]) / self.eps
        return (*self._clip(v, w), False)


CONTROLLERS = {'pure_pursuit': PurePursuit, 'feedback_lin': FeedbackLinearization}
