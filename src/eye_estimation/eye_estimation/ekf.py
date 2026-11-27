"""EKF for the robot pose (x, y, theta) in W. Pure numpy, no ROS.

It predicts with odometry increments and applies camera fixes. A fix is
stamped with its capture time, about 0.15 s in the past, so predict() keeps a
short history of (stamp, state, P, delta) and update() rewinds to the fix's
stamp, applies it and replays the deltas since.

Still to do (workstream C, see SPEC 6.3 and 6.8):
  TODO tune k_d / k_th from a real odometry log; measure the video delay.
  TODO recover when every fix is being gated out (reset after N in a row).
  TODO second measurement source: scan-to-map ICP, with its own covariance.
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

    def __init__(self, k_d=0.03, k_th=0.05, history=1.0):
        self.k_d = k_d             # odometry noise, std per sqrt(metre)
        self.k_th = k_th           # std per sqrt(radian), and per sqrt(metre) of travel
        self.history = history     # seconds of predictions kept for late fixes
        self.x = None              # not initialised until the first fix
        self.P = None
        self.past = []             # (stamp, x, P, delta), state taken before that delta
        self.late = 0              # fixes dropped for being older than the history

    @property
    def ready(self):
        return self.x is not None

    def reset(self, x, P):
        self.x = np.array(x, dtype=float)
        self.P = np.array(P, dtype=float)

    def predict(self, delta, stamp=None):
        """Move the estimate by an odometry increment (dx, dy, dtheta) in the body frame.

        `stamp` is the odometry time. Give it to let update() take late fixes.
        """
        if stamp is not None:
            self.past.append((stamp, self.x, self.P, delta))
            while self.past[0][0] < stamp - self.history:
                self.past.pop(0)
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

    def update(self, z, R, stamp=None, gate=CHI2_3DOF_997):
        """Apply a camera fix z = (x, y, theta) with covariance R, captured at `stamp`.

        Returns False if the fix was gated out or older than the history (counted in
        `late`). Either way the state, covariance and history are left as they were.
        """
        past = self.past
        if stamp is None or not past or stamp >= past[-1][0]:
            fused = self._fuse(self.x, self.P, z, R, gate)
            if fused is None:
                return False
            self.x, self.P = fused
            return True
        if stamp < past[0][0]:
            self.late += 1
            return False
        # past[i] holds the state before its delta, so the state at the time of past[i]
        # is the one stored in past[i + 1] (or the current one for the newest entry).
        i = min(range(len(past)), key=lambda k: abs(past[k][0] - stamp))
        x, P = (past[i + 1][1], past[i + 1][2]) if i + 1 < len(past) else (self.x, self.P)
        fused = self._fuse(x, P, z, R, gate)
        if fused is None:
            return False
        x, P = fused
        replayed = []
        for t, _, _, delta in past[i + 1:]:
            replayed.append((t, x, P, delta))
            x, P = self._move(x, P, delta)
        self.past[i + 1:] = replayed
        self.x, self.P = x, P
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
