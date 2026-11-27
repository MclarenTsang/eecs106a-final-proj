"""Play a recording through the EKF, costmap, planner and controller, and save the run_sim plot.

    python tools/run_sim.py --scenario realistic --record run.npz    # make a recording
    python tools/replay.py run.npz --plot replay.png
    python tools/replay.py real.npz --plot real.png --goal 2.5 1.5   # a real run, your own goal

Recordings come from `tools/run_sim.py --record` or, for the real robots, from a
ROS bag via `tools/bag_to_recording.py`. The stack is the same code run_sim uses
(stack.py), fed the messages in the order they reached the laptop.

The replay is open loop: the controller computes what it would have sent, but
the recorded robot moves the way it actually moved. So the EKF track, the map
and the plans are what the stack would have produced on that data; the
commands are printed for comparison but do not change anything.

A recording with no camera fixes (raw teleop data, before perception works)
runs odometry only: the EKF starts at the first odometry pose, so `world` is
the odometry frame.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from stack import CONTROL_PERIOD, SCAN_MATCHING, Stack  # noqa: E402
from recording import Recording  # noqa: E402
from run_sim import marked_points, save_plot  # noqa: E402
from eye_control.controllers import CONTROLLERS  # noqa: E402

ODOM_ONLY_COV = np.diag([1e-6, 1e-6, 1e-6])


def replay(rec, controller='pure_pursuit', goal=None, recovery=True, robot_radius=0.105,
           use_lidar=True, scan_matching=None):
    """Feed a Recording through a Stack. Returns a result dict shaped like run_sim.run()'s.

    `scan_matching` None: as the recording was made (run_sim stores it), else the Stack default.
    """
    meta = rec.meta
    if goal is None and meta.get('goal') is not None:
        goal = meta['goal']
    if scan_matching is None:
        scan_matching = meta.get('scan_matching', SCAN_MATCHING)
    stack = Stack(goal, controller, robot_radius=robot_radius, recovery=recovery,
                  use_lidar=use_lidar, scan_matching=scan_matching)
    odom_only = rec.count('fix') == 0
    log = dict(t=[], est=[], truth=[], fixes=[], cmd_t=[], cmd=[], track_err=[])

    events = list(rec.events())
    if not events:
        raise ValueError('the recording is empty')
    next_control = events[0][0]
    for i, (t, stream, item) in enumerate(events):
        if stream == 'odom':
            if odom_only and not stack.ekf.ready:
                stack.ekf.reset(item['pose'], ODOM_ONLY_COV)
            stack.on_odom(item['pose'], t)
        elif stream == 'fix':
            log['fixes'].append(np.asarray(item['pose'])[:2])
            stack.on_fix(item['pose'], item['cov'], float(item['stamp']))
        elif stream == 'scan':
            stack.on_scan(item['ranges'], rec.scan_angle_min, rec.scan_angle_increment,
                          rec.scan_range_min, stamp=t)
        elif stream == 'grid':
            stack.on_grid(item['data'], rec.grid_resolution, rec.grid_origin)

        last_at_t = i + 1 == len(events) or events[i + 1][0] > t
        if not last_at_t:
            continue                       # finish every message that arrived at t first
        if stack.ekf.ready:
            log['t'].append(t)
            log['est'].append(stack.ekf.x.copy())
        while stack.ekf.ready and t >= next_control:
            next_control += CONTROL_PERIOD
            log['cmd_t'].append(t)
            log['cmd'].append(stack.control(t))

    est = np.array(log['est']).reshape(-1, 3)
    est_rms = math.nan
    if rec.count('truth') and len(est):
        truth_t = rec.array('truth', 't')
        truth = rec.array('truth', 'pose')
        log['truth'] = truth
        at = np.array([np.interp(log['t'], truth_t, truth[:, k]) for k in range(2)]).T
        est_rms = float(np.sqrt(np.mean(np.sum((est[:, :2] - at) ** 2, axis=1))))

    scene = {k: meta[k] for k in ('arena', 'boxes', 'eye', 'start') if k in meta}
    scene['goal'] = None if goal is None else list(goal)
    duration = events[-1][0] - events[0][0]
    return dict(
        scene=scene, log=log, path=stack.points, grid=stack.grid, stack=stack,
        marks=marked_points(stack) if stack.grid is not None else None,
        success=None, time=duration, est_rms=est_rms, odom_only=odom_only,
        replans=stack.replans, fixes_used=stack.accepted, fixes_gated=stack.rejected,
        status='odometry only' if odom_only else 'replayed',
        title=f"replay ({meta.get('source', 'recording')}"
              f"{', ' + meta['scenario'] if 'scenario' in meta else ''}) / {controller}",
    )


def compare_commands(rec, result):
    """RMS difference between the recorded and the replayed commands, or None."""
    if not rec.count('cmd') or not result['log']['cmd']:
        return None
    t_rec = rec.array('cmd', 't')
    c_rec = rec.array('cmd', 'cmd')
    t_new = np.asarray(result['log']['cmd_t'])
    c_new = np.array([c if c is not None else (0.0, 0.0) for c in result['log']['cmd']])
    at = np.array([np.interp(t_new, t_rec, c_rec[:, k]) for k in range(2)]).T
    return np.sqrt(np.mean((c_new - at) ** 2, axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('recording', help='.npz from run_sim.py --record or bag_to_recording.py')
    parser.add_argument('--controller', default='pure_pursuit', choices=sorted(CONTROLLERS))
    parser.add_argument('--goal', type=float, nargs=2, metavar=('X', 'Y'),
                        help="goal in world (default: the recording's)")
    parser.add_argument('--no-recovery', action='store_true')
    parser.add_argument('--no-lidar', action='store_true')
    parser.add_argument('--scan-matching', action=argparse.BooleanOptionalAction,
                        help="default: as the recording was made")
    parser.add_argument('--plot', metavar='FILE', help='save the run_sim picture of the replay')
    args = parser.parse_args()

    rec = Recording.load(args.recording)
    result = replay(rec, args.controller, args.goal, recovery=not args.no_recovery,
                    use_lidar=not args.no_lidar, scan_matching=args.scan_matching)
    counts = ', '.join(f'{rec.count(s)} {s}' for s in ('odom', 'scan', 'fix', 'grid', 'cmd'))
    print(f"{args.recording}: {result['time']:.1f} s, {counts}")
    if result['odom_only']:
        print('no camera fixes: odometry only, world = odometry frame')
    print(f"replans={result['replans']}  fixes={result['fixes_used']}"
          f"(+{result['fixes_gated']} gated)"
          + (f"  ekf_rms={100 * result['est_rms']:.1f}cm" if np.isfinite(result['est_rms']) else ''))
    diff = compare_commands(rec, result)
    if diff is not None:
        print(f'replayed vs recorded commands: RMS difference v {diff[0]:.3f} m/s, '
              f'w {diff[1]:.3f} rad/s')
    if args.plot:
        save_plot(result, args.plot)
        print(f'saved {args.plot}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
