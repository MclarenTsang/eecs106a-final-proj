"""EKF for the robot pose (x, y, theta) in W. Pure numpy, no ROS.

BASELINE. It predicts with odometry increments and applies camera fixes the
moment they arrive. That is enough to close the loop in the simulator.

Still to do (workstream C, see SPEC 6.3 and 6.8):
  TODO delay compensation: a fix is stamped with its capture time, about 0.15 s
       in the past. Keep a short history of (stamp, state, P, delta); on a fix,
       rewind to its stamp, update, replay the deltas. `update()` takes the
       stamp already but ignores it.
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

    def __init__(self, k_d=0.03, k_th=0.05):
        self.k_d = k_d             # odometry noise, std per sqrt(metre)
        self.k_th = k_th           # std per sqrt(radian), and per sqrt(metre) of travel
        self.x = None              # not initialised until the first fix
        self.P = None

    @property
    def ready(self):
        return self.x is not None

    def reset(self, x, P):
        self.x = np.array(x, dtype=float)
        self.P = np.array(P, dtype=float)

    def predict(self, delta):
        """Move the estimate by an odometry increment (dx, dy, dtheta) in the body frame."""
        dx, dy, dth = delta
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        self.x = np.array([self.x[0] + c * dx - s * dy,
                           self.x[1] + s * dx + c * dy,
                           wrap(self.x[2] + dth)])
        F = np.array([[1.0, 0.0, -s * dx - c * dy],
                      [0.0, 1.0, c * dx - s * dy],
                      [0.0, 0.0, 1.0]])
        G = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        dist = math.hypot(dx, dy)
        Q = np.diag([self.k_d ** 2 * dist, self.k_d ** 2 * dist,
                     self.k_th ** 2 * (abs(dth) + dist)])
        self.P = F @ self.P @ F.T + G @ Q @ G.T

    def update(self, z, R, stamp=None, gate=CHI2_3DOF_997):
        """Apply a camera fix z = (x, y, theta) with covariance R. Returns False if gated out."""
        y = np.asarray(z, dtype=float) - self.x
        y[2] = wrap(y[2])
        S = self.P + R
        S_inv = np.linalg.inv(S)
        if gate is not None and float(y @ S_inv @ y) > gate:
            return False
        K = self.P @ S_inv
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        self.P = (np.eye(3) - K) @ self.P
        return True
