"""Second position fix: match a LiDAR scan to the occupied cells of the map. Pure numpy, no ROS."""
import math

import numpy as np

GATE = 0.15                  # m. Pairs further apart than this are not the same wall; must exceed the start error
MAX_ITERS = 40               # point-to-point ICP creeps: 17 iterations from 5 cm / 5 deg off, 34 from 20 cm / 15 deg; past this, reject
TOL_XY, TOL_TH = 1e-3, 1e-3  # m, rad. An update this small is converged (a cell is 25 mm: finer is noise)
MIN_MATCHED = 30             # 30 of 360 beams; fewer cannot pin down a pose
MAX_RMS_CELLS = 2.0          # reject a fit whose pairs are on average further apart than 2 cells
MIN_YAW_STD = math.radians(1.0)   # beam angles and the grid are not better than this


def occupied_points(occupied, resolution, origin=(0.0, 0.0)):
    """Centres of the True cells of a [ny, nx] mask, as an (n, 2) array in the world frame."""
    iy, ix = np.nonzero(occupied)
    return np.stack([origin[0] + (ix + 0.5) * resolution, origin[1] + (iy + 0.5) * resolution], axis=1)


def scan_points(ranges, range_min, angle_min, angle_increment, *, laser=(0., 0., 0.),
                range_max=math.inf):
    """Finite returns beyond range_min as (n, 2) points in the robot frame, plus their ranges."""
    ranges = np.asarray(ranges, dtype=float)
    x, y, yaw = laser
    angles = yaw + angle_min + np.arange(len(ranges)) * angle_increment
    keep = np.isfinite(ranges) & (ranges >= range_min) & (ranges < range_max)
    r, a = ranges[keep], angles[keep]
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], axis=1), r


def pair(points, map_points, gate):
    """Nearest map point for each point, and which pairs are within the gate."""
    # |p-m|^2 is smallest where p.m - |m|^2/2 is largest: one float32 matmul (5x faster than
    # float64 here). Only the choice of neighbour uses it; the distances below are exact.
    m = np.c_[map_points, -0.5 * (map_points ** 2).sum(1)].astype(np.float32)
    nearest = (np.c_[points, np.ones(len(points))].astype(np.float32) @ m.T).argmax(axis=1)
    target = map_points[nearest]
    dist = np.hypot(*(points - target).T)
    return target, dist <= gate, dist


def match(ranges, pose_guess, map_points, resolution, range_min=0.12, angle_min=0.0,
          angle_increment=None, gate=GATE, *, laser=(0., 0., 0.), range_max=math.inf):
    """-> (pose, cov, n_matched). pose is None when the match is rejected."""
    if angle_increment is None:
        angle_increment = 2 * math.pi / len(ranges)
    pts, r = scan_points(ranges, range_min, angle_min, angle_increment,
                         laser=laser, range_max=range_max)
    map_points = np.asarray(map_points, dtype=float)
    x, y, yaw = (float(v) for v in pose_guess)
    if len(pts) < MIN_MATCHED or len(map_points) == 0:
        return None, None, len(pts)

    for _ in range(MAX_ITERS):
        c, s = math.cos(yaw), math.sin(yaw)
        world = pts @ np.array([[c, s], [-s, c]]) + [x, y]
        target, ok, dist = pair(world, map_points, gate)
        n = int(ok.sum())
        if n < MIN_MATCHED:
            return None, None, n
        p, q = world[ok], target[ok]
        pc, qc = p.mean(0), q.mean(0)
        dp, dq = p - pc, q - qc
        dth = math.atan2((dp[:, 0] * dq[:, 1] - dp[:, 1] * dq[:, 0]).sum(), (dp * dq).sum())
        c, s = math.cos(dth), math.sin(dth)
        t = qc - np.array([c * pc[0] - s * pc[1], s * pc[0] + c * pc[1]])
        x, y = c * x - s * y + t[0], s * x + c * y + t[1]    # apply the correction to the pose
        yaw += dth
        if np.hypot(*t) < TOL_XY and abs(dth) < TOL_TH:
            break
    else:
        return None, None, n        # still moving: gated residuals look fine mid-slide, so do not trust it

    rms = math.sqrt(float((dist[ok] ** 2).mean()))
    if rms > MAX_RMS_CELLS * resolution:
        return None, None, n
    var_xy = max(rms, resolution) ** 2          # one cell is the most the grid can justify
    std_th = max(rms / float(np.median(r[ok])), MIN_YAW_STD)   # residual seen from a typical range
    pose = np.array([x, y, (yaw + math.pi) % (2 * math.pi) - math.pi])
    return pose, np.diag([var_xy, var_xy, std_th ** 2]), n
