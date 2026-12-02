"""EKF for the robot pose (x, y, theta) in W. Pure numpy, no ROS.

It predicts with odometry increments and applies camera fixes. A fix is
stamped with its capture time, about 0.15 s in the past, so predict() keeps a
short history of (stamp, state, P, delta) and update() rewinds to the fix's
stamp, applies it and replays the deltas since.

If every fix is gated out for `reset_after` seconds the filter is lost (the robot was moved, or
it started wrong): it resets to the latest fix instead of rejecting fixes for ever.

Still to do (workstream C, see SPEC 6.3 and 6.8):
  TODO tune k_d / k_th from a real odometry log; measure the video delay.
"""
import math

import numpy as np

CHI2_3DOF_997 = 14.16              # 99.7 % gate for a 3-dimensional measurement


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def odom_delta(prev, cur):
    """Motion from odometry pose `prev` to `cur`, expressed in the `prev` body frame.

    Using increments means the odom frame's origin does not matter, so the
    filter works wherever the TurtleBot happened to be when it booted.
    """
    dx, dy = cur[0] - prev[0], cur[1] - prev[1]
    c, s = math.cos(prev[2]), math.sin(prev[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(cur[2] - prev[2])])


class PoseEKF:

    def __init__(self, k_d=0.03, k_th=0.05, history=1.0, reset_after=1.0):
        self.k_d = k_d             # odometry noise, std per sqrt(metre)
        self.k_th = k_th           # std per sqrt(radian), and per sqrt(metre) of travel
        self.history = history     # seconds of predictions kept for late fixes
        self.x = None              # not initialised until the first fix
        self.P = None
        self.past = []             # (stamp, x, P, delta), state taken before that delta
        self.corrections = {}      # accepted (pose, covariance) updates by odometry stamp
        self.late = 0              # fixes dropped for being older than the history
        self.reset_after = reset_after   # seconds of gated fixes (capture time) before a reset
        self.resets = 0            # times the filter reset itself because it was lost
        self.gated_first = None    # capture stamps of the first and the latest fix in the current
        self.gated_last = None     # run of gated fixes (None: no run); an accepted fix ends it
        self.since = -math.inf     # captures older than this predate the last reset

    @property
    def ready(self):
        return self.x is not None

    def reset(self, x, P):
        self.x = np.array(x, dtype=float)
        self.P = np.array(P, dtype=float)
        self.past = []
        self.corrections.clear()
        self.gated_first = self.gated_last = None

    def predict(self, delta, stamp=None):
        """Move the estimate by an odometry increment (dx, dy, dtheta) in the body frame.

        `stamp` is the odometry time. Give it to let update() take late fixes.
        """
        if stamp is not None:
            self.past.append((stamp, self.x, self.P, delta))
            while self.past[0][0] < stamp - self.history:
                expired, *_ = self.past.pop(0)
                self.corrections.pop(expired, None)
        self.x, self.P = self._move(self.x, self.P, delta)

    def _move(self, x, P, delta):
        dx, dy, dth = delta
        c, s = math.cos(x[2]), math.sin(x[2])
        x = np.array([x[0] + c * dx - s * dy,
                      x[1] + s * dx + c * dy,
                      wrap(x[2] + dth)])
        F = np.array([[1.0, 0.0, -s * dx - c * dy],
                      [0.0, 1.0, c * dx - s * dy],
                      [0.0, 0.0, 1.0]])
        G = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        dist = math.hypot(dx, dy)
        Q = np.diag([self.k_d ** 2 * dist, self.k_d ** 2 * dist,
                     self.k_th ** 2 * (abs(dth) + dist)])
        return x, F @ P @ F.T + G @ Q @ G.T

    def update(self, z, R, stamp=None, gate=CHI2_3DOF_997, *, allow_reset=True):
        """Apply a camera fix z = (x, y, theta) with covariance R, captured at `stamp`.

        Returns False if the fix was gated out or older than the history (counted in
        `late`). Either way the state, covariance and history are left as they were.
        Returns True if it was applied, or if it was the one that made the filter reset.
        Use allow_reset=False for scan matches, which share a map built from this estimate.
        """
        if stamp is not None and stamp < self.since:
            self.late += 1                     # captured before the last reset: that time is gone
            return False
        located = self._locate(stamp)
        if located is None:
            self.late += 1
            return False
        i, x, P = located
        fused = self._fuse(x, P, z, R, gate)
        if fused is None:
            return self._gated(z, R, stamp) if allow_reset else False
        if allow_reset:
            self.gated_first = None
        if self.past:
            step = self.past[-1 if i is None else i][0]
            self.corrections.setdefault(step, []).append((np.array(z), np.array(R)))
        x, P = fused
        if i is None:
            self.x, self.P = x, P
            return True
        replayed = []
        for t, _, _, delta in self.past[i + 1:]:
            replayed.append((t, x, P, delta))
            x, P = self._move(x, P, delta)
            for fix, covariance in self.corrections.get(t, ()):
                x, P = self._fuse(x, P, fix, covariance, gate=None)
        self.past[i + 1:] = replayed
        self.x, self.P = x, P
        return True

    def state_at(self, stamp):
        """(x, P) at `stamp`, the state update() fuses a fix captured then into. None if older than
        the history; the current state if `stamp` is None or not older than the latest odometry."""
        located = self._locate(stamp)
        return None if located is None else located[1:]

    def _locate(self, stamp):
        """(i, x, P): the state at `stamp` and the history index to replay from (None: the latest
        state, nothing to replay), or None if `stamp` is older than the history."""
        past = self.past
        if stamp is None or not past or stamp >= past[-1][0]:
            return None, self.x, self.P
        if stamp < past[0][0]:
            return None
        # past[i] holds the state before its delta, so the state at the time of past[i]
        # is the one stored in past[i + 1] (or the current one for the newest entry).
        i = min(range(len(past)), key=lambda k: abs(past[k][0] - stamp))
        if i + 1 < len(past):
            return i, past[i + 1][1], past[i + 1][2]
        return i, self.x, self.P

    def _gated(self, z, R, stamp):
        """A fix was gated out. If that makes `reset_after` seconds of them, reset to it.

        A run of gated fixes is only "every fix for reset_after seconds" if it is dense: when two
        gated fixes are more than reset_after / 2 apart (a blackout between them), the run
        restarts at the second. So a reset needs at least three gated fixes in a row spanning
        reset_after, and an outlier before a blackout plus one after it never adds up to a reset.
        Returns True if it reset.
        """
        if stamp is None:
            return False                               # no clock, no reset
        if self.gated_first is None or stamp - self.gated_last > self.reset_after / 2:
            self.gated_first = stamp
        self.gated_last = stamp
        if stamp - self.gated_first < self.reset_after:
            return False
        self.reset(z, R)                               # also clears the history and the run
        self.since = stamp
        self.resets += 1
        return True

    def _fuse(self, x, P, z, R, gate):
        """The EKF correction. Returns (x, P), or None if the fix is gated out."""
        y = np.asarray(z, dtype=float) - x
        y[2] = wrap(y[2])
        S = P + R
        S_inv = np.linalg.inv(S)
        if gate is not None and float(y @ S_inv @ y) > gate:
            return None
        K = P @ S_inv
        x = x + K @ y
        x[2] = wrap(x[2])
        return x, (np.eye(3) - K) @ P
