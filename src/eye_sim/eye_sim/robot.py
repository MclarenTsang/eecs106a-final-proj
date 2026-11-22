"""Unicycle robot with wheel slip and drifting odometry. Pure numpy, no ROS."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RobotParams:
    # Defaults are a TurtleBot3 Burger. Confirm against our unit.
    radius: float = 0.105          # footprint radius (m)
    v_max: float = 0.22            # m/s
    w_max: float = 2.84            # rad/s
    a_max: float = 1.0             # m/s^2
    alpha_max: float = 6.0         # rad/s^2
    cmd_timeout: float = 0.5       # s without a cmd_vel before the base stops itself

    # True motion differs from the command (slip). std per sqrt(m) and per sqrt(rad).
    slip_d: float = 0.01
    slip_th: float = 0.02
    # Odometry differs from true motion: a fixed scale error (drift) plus noise.
    odom_scale_d: float = 0.01     # reads 1 % long
    odom_scale_th: float = 0.02    # reads turns 2 % large
    odom_noise_d: float = 0.005
    odom_noise_th: float = 0.01


def integrate(pose, ds, dth):
    """Advance (x, y, theta) by arc length ds and turn dth (midpoint rule)."""
    x, y, th = pose
    mid = th + 0.5 * dth
    th = math.atan2(math.sin(th + dth), math.cos(th + dth))
    return np.array([x + ds * math.cos(mid), y + ds * math.sin(mid), th])


class Robot:

    def __init__(self, params, pose, rng):
        self.p = params
        self.rng = rng
        self.pose = np.array(pose, dtype=float)   # ground truth in W
        self.odom = np.zeros(3)                   # what the wheels report; starts at 0 like the real base
        self.v = 0.0                              # current true velocities
        self.w = 0.0
        self.odom_v = 0.0
        self.odom_w = 0.0
        self.collided = False                     # latched: has it ever hit something

    def step(self, v_cmd, w_cmd, dt, world):
        p = self.p
        v_cmd = float(np.clip(v_cmd, -p.v_max, p.v_max))
        w_cmd = float(np.clip(w_cmd, -p.w_max, p.w_max))
        self.v += float(np.clip(v_cmd - self.v, -p.a_max * dt, p.a_max * dt))
        self.w += float(np.clip(w_cmd - self.w, -p.alpha_max * dt, p.alpha_max * dt))

        ds = self.v * dt
        dth = self.w * dt
        ds_true = ds + self.rng.normal(0.0, p.slip_d * math.sqrt(abs(ds)))
        dth_true = dth + self.rng.normal(0.0, p.slip_th * math.sqrt(abs(dth)))

        new_pose = integrate(self.pose, ds_true, dth_true)
        if world.collides(new_pose[0], new_pose[1], p.radius):
            # Blocked: the wheels keep turning (odometry still counts) but the body only rotates.
            self.collided = True
            new_pose = integrate(self.pose, 0.0, dth_true)
        self.pose = new_pose

        ds_odom = ds_true * (1.0 + p.odom_scale_d) + \
            self.rng.normal(0.0, p.odom_noise_d * math.sqrt(abs(ds)))
        dth_odom = dth_true * (1.0 + p.odom_scale_th) + \
            self.rng.normal(0.0, p.odom_noise_th * math.sqrt(abs(dth)))
        self.odom = integrate(self.odom, ds_odom, dth_odom)
        self.odom_v = ds_odom / dt
        self.odom_w = dth_odom / dt
