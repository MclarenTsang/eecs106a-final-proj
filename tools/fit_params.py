"""Measure the simulator's numbers from a recording of the real robots (E4).

    python tools/fit_params.py run1.npz            # a recording from bag_to_recording.py

Prints each quantity next to the value the simulator uses now. Copy the ones
you trust into docs/setup.md ("Measured numbers") and into the code; the test
tests/test_measured_numbers.py checks the two agree.

What it can measure depends on what was recorded and how the robot was driven:

  speed and turn limits   speed held near the peak, from /odom poses over 0.2 s.
                          Drive the robot flat out for a few seconds and spin it
                          in place at full rate, or you measure your driving,
                          not the robot.
  accelerations           change of that speed over 0.1 s windows. Rough: the
                          windows blur a ramp that lasts only a few tenths of
                          a second, so this reads low.
  odometry, LiDAR rates   mean spacing of the messages.
  LiDAR noise             scan-to-scan change of each beam while the robot stands still.
  fix rate and delay      fix stamps (capture time) against arrival times.

Video delay itself (the true capture time) is workstream C's measurement; this
only reads the stamps perception puts on the fixes.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from recording import Recording  # noqa: E402
import stack  # noqa: E402,F401  (sets up the package paths)
from eye_sim.robot import RobotParams  # noqa: E402
from eye_sim.sensors import EyeParams, LidarParams  # noqa: E402
from eye_sim.simulator import SimConfig  # noqa: E402

STILL = 1e-3                       # |v| (m/s) and |w| (rad/s) below which the robot counts as still


def rate(t):
    """Messages per second. Leaves out gaps over 1 s (a paused bag, a dropped link)."""
    dt = np.diff(np.asarray(t, dtype=float))
    dt = dt[dt < 1.0]
    return float(len(dt) / dt.sum()) if len(dt) > 1 and dt.sum() > 0 else math.nan


def windowed_speeds(t, pose, window=0.2):
    """Forward speed and turn rate from odometry poses over `window` seconds.

    Pose differences are much less noisy than the per-message twist.
    Returns (times, v, w), times at the window centres.
    """
    t = np.asarray(t, dtype=float)
    pose = np.asarray(pose, dtype=float)
    k = max(1, int(round(window * rate(t))))
    if len(t) <= k:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    dt = t[k:] - t[:-k]
    d = pose[k:, :2] - pose[:-k, :2]
    heading = pose[:-k, 2]
    v = (d[:, 0] * np.cos(heading) + d[:, 1] * np.sin(heading)) / dt
    dth = (pose[k:, 2] - pose[:-k, 2] + np.pi) % (2 * np.pi) - np.pi
    return 0.5 * (t[k:] + t[:-k]), v, dth / dt


def derivative(t, x, window=0.1):
    """Rate of change of x over `window` seconds."""
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    k = max(1, int(round(window * rate(t))))
    if len(t) <= k:
        return np.zeros(0)
    return (x[k:] - x[:-k]) / (t[k:] - t[:-k])


def plateau(x):
    """The level a signal holds near its peak: median of the samples above 80 % of the
    99th percentile. On a full-speed drive this is the top speed, not the noisiest sample."""
    x = np.abs(np.asarray(x, dtype=float))
    if not len(x):
        return math.nan
    top = np.percentile(x, 99)
    return float(np.median(x[x >= 0.8 * top]))


def measure(rec):
    """Returns {name: value} for everything this recording can tell."""
    out = {}
    if rec.count('odom') > 2:
        t = rec.array('odom', 't')
        out['odom_rate'] = rate(t)
        pose = rec.array('odom', 'pose')
        _, v, w = windowed_speeds(t, pose, window=0.2)
        out['v_max'] = plateau(v)
        out['w_max'] = plateau(w)
        tw, v, w = windowed_speeds(t, pose, window=0.1)
        out['a_max'] = plateau(derivative(tw, v, window=0.1))
        out['alpha_max'] = plateau(derivative(tw, w, window=0.1))

    if rec.count('scan') > 2:
        t = rec.array('scan', 't')
        ranges = rec.array('scan', 'ranges').astype(float)
        # Keep invalid samples out of both extrema and still-beam noise when
        # reading raw driver data preserved by bag_to_recording.
        ranges[(ranges < rec.scan_range_min) | (ranges >= rec.scan_range_max)] = np.nan
        out['scan_rate'] = rate(t)
        out['n_beams'] = int(ranges.shape[1])
        finite = ranges[np.isfinite(ranges)]
        if finite.size:
            out['scan_range_min_seen'] = float(finite.min())
            out['scan_range_max_seen'] = float(finite.max())
        if rec.count('odom') > 2:
            odom_t = rec.array('odom', 't')
            twist = rec.array('odom', 'twist')
            moving = np.abs(twist).max(axis=1) > STILL
            # A scan pair counts if the robot was still for the whole time between them.
            diffs = []
            for i in range(len(t) - 1):
                between = (odom_t >= t[i] - 0.05) & (odom_t <= t[i + 1] + 0.05)
                if between.any() and not moving[between].any():
                    with np.errstate(invalid='ignore'):
                        d = ranges[i + 1] - ranges[i]
                    diffs.append(d[np.isfinite(d)])
            if diffs:
                d = np.concatenate(diffs)
                d = d[np.abs(d) < 0.1]               # beams that flicker between two surfaces
                out['scan_noise'] = float(np.std(d) / math.sqrt(2.0))
                out['still_scan_pairs'] = len(diffs)

    if rec.count('fix') > 2:
        stamps = rec.array('fix', 'stamp')
        arrive = rec.array('fix', 't')
        delay = arrive - stamps
        out['fix_rate'] = float((len(stamps) - 1) / (stamps.max() - stamps.min()))
        out['fix_delay'] = float(np.mean(delay))
        out['fix_delay_jitter'] = float(np.std(delay))

    if rec.count('grid') > 2:
        out['grid_rate'] = rate(rec.array('grid', 'stamp'))
    return out


def current_values():
    """What the simulator uses now, under the same names as measure()."""
    robot, lidar, eye = RobotParams(), LidarParams(), EyeParams()
    return dict(odom_rate=SimConfig.odom_rate, v_max=robot.v_max, w_max=robot.w_max,
                a_max=robot.a_max, alpha_max=robot.alpha_max, scan_rate=lidar.rate,
                n_beams=lidar.n_beams, scan_range_min_seen=lidar.range_min,
                scan_range_max_seen=lidar.range_max, scan_noise=lidar.noise,
                fix_rate=eye.rate, fix_delay=eye.delay, fix_delay_jitter=eye.delay_jitter,
                grid_rate=eye.grid_rate)


WHERE = dict(
    odom_rate='SimConfig.odom_rate', v_max='RobotParams.v_max', w_max='RobotParams.w_max',
    a_max='RobotParams.a_max', alpha_max='RobotParams.alpha_max', scan_rate='LidarParams.rate',
    n_beams='LidarParams.n_beams', scan_range_min_seen='LidarParams.range_min (lower bound)',
    scan_range_max_seen='LidarParams.range_max (lower bound)', scan_noise='LidarParams.noise',
    fix_rate='EyeParams.rate (minus dropout)', fix_delay='EyeParams.delay',
    fix_delay_jitter='EyeParams.delay_jitter', grid_rate='EyeParams.grid_rate',
    still_scan_pairs='(how many still scan pairs the noise is from)')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('recording')
    args = parser.parse_args()
    rec = Recording.load(args.recording)
    measured = measure(rec)
    now = current_values()
    print(f"{'quantity':<22} {'measured':>10} {'simulator':>10}  where")
    for key, value in measured.items():
        sim = now.get(key)
        print(f"{key:<22} {value:>10.4g} {'' if sim is None else format(sim, '>10.4g'):>10}  "
              f"{WHERE.get(key, '')}")
    if not measured:
        print('nothing to measure: the recording has no odom, scan, fix or grid messages')


if __name__ == '__main__':
    main()
