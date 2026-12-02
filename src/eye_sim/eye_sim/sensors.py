"""Simulated LiDAR and the Reachy 'eye'. Pure numpy, no ROS.

The eye stands in for Reachy plus the perception nodes: it turns its head,
and produces the two things perception will publish on the real system:
a robot pose fix (late, noisy, sometimes missing) and an obstacle grid.
"""
import math
from dataclasses import dataclass

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class LidarParams:
    # TurtleBot3 LDS: one beam per degree.
    n_beams: int = 360
    range_min: float = 0.12
    range_max: float = 3.5
    noise: float = 0.01            # std (m)
    rate: float = 5.0              # Hz


def lidar_scan(world, pose, params, rng):
    """Ranges for beams at angle i * 2 pi / n in the robot frame. inf means no return."""
    angles = pose[2] + np.arange(params.n_beams) * (2 * np.pi / params.n_beams)
    ranges = world.raycast(pose[:2], angles, params.range_max)
    ranges = ranges + rng.normal(0.0, params.noise, len(ranges))
    ranges[ranges < params.range_min] = np.inf
    return ranges.astype(np.float32)


@dataclass
class EyeParams:
    x: float = 1.5                 # where Reachy stands, in W
    y: float = -0.6
    height: float = 0.75           # camera height above the floor (m). The swept parameter.
    facing: float = math.pi / 2    # direction Reachy's base faces
    hfov: float = math.radians(75.0)
    focal_px: float = 828.0
    range_min: float = 0.3
    range_max: float = 4.0

    mode: str = 'auto'             # 'fixed' | 'auto' (built-in tracker) | 'commanded' (head tracker node)
    pan_limit: float = math.radians(155.0)
    pan_rate: float = math.radians(90.0)     # rad/s
    deadband: float = math.radians(15.0)     # 'auto' only: move when the robot is this far off centre

    rate: float = 15.0             # fixes per second
    delay: float = 0.15            # capture -> arrival (s)
    delay_jitter: float = 0.03
    dropout: float = 0.05          # chance a frame gives no fix
    pixel_noise: float = 1.5       # std of image error (px)
    heading_noise: float = math.radians(2.0)
    tag_z: float = 0.25            # nominal side-tag centre in eye_perception/config/tags.yaml
    tag_size: float = 0.08

    grid_rate: float = 2.0
    grid_resolution: float = 0.025


@dataclass
class Fix:
    stamp: float                   # capture time, not arrival time
    pose: np.ndarray               # (x, y, theta) in W
    cov: np.ndarray                # 3x3


@dataclass
class ObstacleGrid:
    stamp: float
    data: np.ndarray               # int8 [ny, nx]: 0 free, 100 occupied, -1 unknown
    resolution: float
    origin: tuple = (0.0, 0.0)


class Eye:

    def __init__(self, params, world, rng):
        self.p = params
        self.world = world
        self.rng = rng
        self.pan = 0.0             # head direction relative to `facing`
        self.pan_cmd = 0.0
        self.blackout_until = -1.0
        self._pending = []         # (arrival time, Fix or ObstacleGrid)

    @property
    def xy(self):
        return np.array([self.p.x, self.p.y])

    @property
    def axis(self):
        """Direction the camera points, in W."""
        return self.p.facing + self.pan

    def blackout(self, t, duration):
        """No fixes and no grids for `duration` seconds (hand over the lens, dropped video)."""
        self.blackout_until = t + duration

    def in_view(self, points):
        """Inside the horizontal field of view and range. Ignores occlusion."""
        d = np.asarray(points, dtype=float) - self.xy
        dist = np.hypot(d[..., 0], d[..., 1])
        bearing = np.arctan2(d[..., 1], d[..., 0])
        return ((np.abs(wrap(bearing - self.axis)) < self.p.hfov / 2) &
                (dist > self.p.range_min) & (dist < self.p.range_max))

    def step(self, dt, robot_pose):
        """Move the head. In 'auto' mode re-centre on the robot once it leaves the dead-band."""
        p = self.p
        if p.mode == 'fixed':
            return
        if p.mode == 'auto':
            d = robot_pose[:2] - self.xy
            bearing = wrap(math.atan2(d[1], d[0]) - p.facing)
            if abs(wrap(bearing - self.pan)) > p.deadband:
                self.pan_cmd = bearing
        target = float(np.clip(self.pan_cmd, -p.pan_limit, p.pan_limit))
        self.pan += float(np.clip(target - self.pan, -p.pan_rate * dt, p.pan_rate * dt))

    def fix_covariance(self, robot_xy):
        """How uncertain a fix is at this spot.

        Along the viewing ray one pixel of error moves the ground point by about
        (d^2 + h^2) / (h f)  (SPEC 6.2), so low cameras are much worse. Below the
        tag's own size the tag acts as the baseline instead, hence the max().
        """
        p = self.p
        d_vec = np.asarray(robot_xy, dtype=float) - self.xy
        d = float(np.hypot(*d_vec))
        h = max(abs(p.height - p.tag_z), p.tag_size)
        sigma_range = max(p.pixel_noise * (d * d + h * h) / (h * p.focal_px), 0.002)
        sigma_cross = max(p.pixel_noise * math.hypot(d, h) / p.focal_px, 0.002)
        sigma_th = p.heading_noise * (1.0 + d)
        c, s = d_vec / max(d, 1e-9)
        rot = np.array([[c, -s], [s, c]])
        cov = np.zeros((3, 3))
        cov[:2, :2] = rot @ np.diag([sigma_range ** 2, sigma_cross ** 2]) @ rot.T
        cov[2, 2] = sigma_th ** 2
        return cov

    def capture_fix(self, t, robot_pose):
        """Take a frame now. If the robot is seen, queue a fix that arrives after the video delay."""
        p = self.p
        if t < self.blackout_until or self.rng.random() < p.dropout:
            return
        xy = robot_pose[:2]
        if not self.in_view(xy):
            return
        if not self.world.sight_clear(self.xy, p.height, xy, p.tag_z)[0]:
            return
        cov = self.fix_covariance(xy)
        noisy = robot_pose + self.rng.multivariate_normal(np.zeros(3), cov)
        noisy[2] = wrap(noisy[2])
        self._queue(t, Fix(t, noisy, cov))

    def capture_grid(self, t):
        """What the eye can say about the floor right now.

        Free where it sees bare floor, occupied on any box it can see, unknown
        outside the view and in the shadow behind each box. Simplification: a
        visible box is marked over its whole footprint, where real perception
        only gets the near edge.
        """
        if t < self.blackout_until:
            return
        p = self.p
        centres = self.world.cell_centres(p.grid_resolution)
        flat = centres.reshape(-1, 2)
        in_view = self.in_view(flat)
        data = np.full(len(flat), UNKNOWN, dtype=np.int8)
        data[in_view & self.world.sight_clear(self.xy, p.height, flat, 0.0)] = FREE
        for box in self.world.boxes.values():
            if not box.visible:
                continue
            inside = self.world.box_mask(box, flat) & in_view
            if inside.any():
                top = min(box.height, p.height)
                seen = self.world.sight_clear(self.xy, p.height, flat[inside], top, skip=box.name)
                data[np.flatnonzero(inside)[seen]] = OCCUPIED
        grid = ObstacleGrid(t, data.reshape(centres.shape[:2]), p.grid_resolution)
        self._queue(t, grid)

    def _queue(self, t, item):
        arrival = t + max(0.0, self.p.delay + self.rng.normal(0.0, self.p.delay_jitter))
        self._pending.append((arrival, item))

    def arrivals(self, t):
        """Everything whose video delay has elapsed by time t, oldest first."""
        due = sorted((a for a in self._pending if a[0] <= t), key=lambda a: a[0])
        self._pending = [a for a in self._pending if a[0] > t]
        return [item for _, item in due]
