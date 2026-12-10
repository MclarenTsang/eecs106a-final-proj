"""Arena, box obstacles, ray casting and line of sight. Pure numpy, no ROS.

World frame W: origin at one arena corner, x along the long edge, y across,
z up. Everything is in metres and radians.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Box:
    """Axis-aligned box. (cx, cy) is the centre, (w, h) the footprint,
    `height` how tall it stands (decides what the eye can see over it).

    `visible=False` is an obstacle perception misses (no tag in the Floor tier,
    a failed segmentation): the eye neither sees it nor is blocked by it, but
    the robot and the LiDAR still hit it.

    `label` is what the object is called on /eye/objects (for example 'bottle').
    Empty means an unlabelled obstacle, reported as 'box'.
    """

    name: str
    cx: float
    cy: float
    w: float
    h: float
    height: float = 0.30
    visible: bool = True
    label: str = ''

    @property
    def bounds(self):
        return (self.cx - self.w / 2, self.cy - self.h / 2,
                self.cx + self.w / 2, self.cy + self.h / 2)

    def segments(self):
        x0, y0, x1, y1 = self.bounds
        return np.array([[x0, y0, x1, y0], [x1, y0, x1, y1],
                         [x1, y1, x0, y1], [x0, y1, x0, y0]])


class World:

    def __init__(self, width, height, boxes=(), walls=True):
        self.width = float(width)
        self.height = float(height)
        self.walls = walls          # arena edge is a physical wall the LiDAR sees
        self.boxes = {b.name: b for b in boxes}

    def move_box(self, name, cx, cy):
        self.boxes[name].cx = float(cx)
        self.boxes[name].cy = float(cy)

    def nearest_box(self, x, y):
        if not self.boxes:
            return None
        return min(self.boxes.values(),
                   key=lambda b: np.hypot(b.cx - x, b.cy - y))

    def segments(self):
        """Every edge the LiDAR can hit, as rows of (x1, y1, x2, y2)."""
        segs = [b.segments() for b in self.boxes.values()]
        if self.walls:
            w, h = self.width, self.height
            segs.append(np.array([[0, 0, w, 0], [w, 0, w, h],
                                  [w, h, 0, h], [0, h, 0, 0]], dtype=float))
        return np.vstack(segs) if segs else np.zeros((0, 4))

    def raycast(self, origin, angles, max_range):
        """Distance to the first edge along each angle. inf if nothing within range."""
        angles = np.asarray(angles, dtype=float)
        segs = self.segments()
        if len(segs) == 0:
            return np.full(len(angles), np.inf)

        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)      # (R, 2) ray directions
        p = segs[:, :2] - np.asarray(origin, dtype=float)           # (S, 2) ray origin -> segment start
        s = segs[:, 2:] - segs[:, :2]                               # (S, 2) segment direction

        # origin + t d = start + u s   ->   t = (p x s) / (d x s),  u = (p x d) / (d x s)
        d_x_s = d[:, None, 0] * s[None, :, 1] - d[:, None, 1] * s[None, :, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (p[:, 0] * s[:, 1] - p[:, 1] * s[:, 0])[None, :] / d_x_s
            u = (p[None, :, 0] * d[:, None, 1] - p[None, :, 1] * d[:, None, 0]) / d_x_s
        hit = (np.abs(d_x_s) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
        ranges = np.where(hit, t, np.inf).min(axis=1)
        ranges[ranges > max_range] = np.inf
        return ranges

    def collides(self, x, y, radius):
        """True if a disc of `radius` at (x, y) touches a box or a wall."""
        if self.walls and (x < radius or y < radius or
                           x > self.width - radius or y > self.height - radius):
            return True
        for b in self.boxes.values():
            x0, y0, x1, y1 = b.bounds
            nx, ny = min(max(x, x0), x1), min(max(y, y0), y1)
            if np.hypot(x - nx, y - ny) < radius:
                return True
        return False

    def clearance(self, x, y):
        """Distance from (x, y) to the nearest box edge or wall."""
        best = np.inf
        if self.walls:
            best = min(x, y, self.width - x, self.height - y)
        for b in self.boxes.values():
            x0, y0, x1, y1 = b.bounds
            nx, ny = min(max(x, x0), x1), min(max(y, y0), y1)
            best = min(best, np.hypot(x - nx, y - ny))
        return best

    def sight_clear(self, cam_xy, cam_h, targets, target_z=0.0, skip=None):
        """Can a camera at cam_xy, height cam_h, see each target at height target_z?

        A box blocks the view when the straight line from camera to target passes
        through its footprint below its top. This is what makes camera height
        matter: a low camera cannot see over the boxes.
        """
        targets = np.atleast_2d(np.asarray(targets, dtype=float))
        c = np.asarray(cam_xy, dtype=float)
        d = targets - c
        clear = np.ones(len(targets), dtype=bool)

        for box in self.boxes.values():
            if box.name == skip or not box.visible:
                continue
            x0, y0, x1, y1 = box.bounds
            # Clip the segment camera -> target against the box footprint (slab test).
            s_in = np.zeros(len(targets))
            s_out = np.ones(len(targets))
            possible = np.ones(len(targets), dtype=bool)
            for axis, lo, hi in ((0, x0, x1), (1, y0, y1)):
                da = d[:, axis]
                parallel = np.abs(da) < 1e-12
                with np.errstate(divide='ignore', invalid='ignore'):
                    a = (lo - c[axis]) / da
                    b = (hi - c[axis]) / da
                s_in = np.maximum(s_in, np.where(parallel, -np.inf, np.minimum(a, b)))
                s_out = np.minimum(s_out, np.where(parallel, np.inf, np.maximum(a, b)))
                possible &= ~(parallel & ((c[axis] < lo) | (c[axis] > hi)))
            crosses = possible & (s_in < s_out)
            # Height of the sight line where it enters and leaves the footprint.
            z_in = cam_h + s_in * (target_z - cam_h)
            z_out = cam_h + s_out * (target_z - cam_h)
            clear &= ~(crosses & (np.minimum(z_in, z_out) < box.height))
        return clear

    def cell_centres(self, resolution):
        """(ny, nx, 2) array of cell-centre coordinates for a grid over the arena."""
        nx = int(round(self.width / resolution))
        ny = int(round(self.height / resolution))
        xs = (np.arange(nx) + 0.5) * resolution
        ys = (np.arange(ny) + 0.5) * resolution
        return np.stack(np.meshgrid(xs, ys), axis=-1)

    def box_mask(self, box, centres):
        x0, y0, x1, y1 = box.bounds
        return ((centres[..., 0] >= x0) & (centres[..., 0] <= x1) &
                (centres[..., 1] >= y0) & (centres[..., 1] <= y1))
