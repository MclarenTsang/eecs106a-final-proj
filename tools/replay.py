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
import csv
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
DEFAULT_STREAMS = ('odom', 'scan', 'fix', 'grid', 'goal')       # what Recording.events() gives


def replay(rec, controller='pure_pursuit', goal=None, recovery=True, robot_radius=0.105,
           use_lidar=True, scan_matching=None, ekf_inputs=None, laser=(0., 0., 0.),
           v_cruise=0.18, margin=0.075, require_lidar_clearance=False, observer=None,
           extra_streams=()):
    """Feed a Recording through a Stack. Returns a result dict shaped like run_sim.run()'s.

    `scan_matching` None: as the recording was made (run_sim stores it), else the Stack default.
    `observer(t, stream, item, stack)` is called after the stack has handled each event, and for
    the `extra_streams` too: tools/draw_field_map.py's way in. Those events go to the observer
    only: they do not move the control ticks or the log, so the result is the same without them.
    """
    meta = rec.meta
    recorded_goals = goal is None and rec.count('goal') > 0
    if goal is None and not recorded_goals:
        goal = meta.get('goal')   # older and plain simulator recordings have one fixed goal
    if scan_matching is None:
        scan_matching = meta.get('scan_matching', SCAN_MATCHING)
    ekf_inputs = ekf_inputs or meta.get('ekf_inputs', 'full')
    no_camera = rec.count('fix') == 0
    if no_camera and ekf_inputs == 'camera':
        raise ValueError('camera-only replay requires recorded camera fixes')
    if no_camera:
        ekf_inputs = 'odom'
    # Compare emitted outputs only when their source stamps match. ROS callbacks may
    # legitimately interleave differently from the offline stack.
    reference_states = {
        float(stamp): pose for stamp, pose in zip(rec.data['state']['stamp'], rec.data['state']['pose'])}
    reference_maps = {float(stamp): grid for stamp, grid in
                      zip(rec.data['lidar_map']['stamp'], rec.data['lidar_map']['data'])}
    position_errors = []
    map_counts = dict(matched=0, different=0, cells=0)

    def compare_map(stamp, lidar):
        reference = reference_maps.get(stamp)
        if reference is not None:
            grid = lidar.percent()
            map_counts['matched'] += 1
            map_counts['different'] += np.count_nonzero(grid != reference)
            map_counts['cells'] += grid.size

    stack = Stack(goal, controller, robot_radius=robot_radius, recovery=recovery, laser=laser,
                  use_lidar=use_lidar, scan_matching=scan_matching, ekf_inputs=ekf_inputs,
                  v_cruise=v_cruise, margin=margin, require_lidar_clearance=require_lidar_clearance,
                  map_observer=compare_map if reference_maps else None)
    log = dict(t=[], est=[], truth=[], fixes=[], cmd_t=[], cmd=[], track_err=[])

    events = list(rec.events(DEFAULT_STREAMS + tuple(s for s in extra_streams
                                                     if s not in DEFAULT_STREAMS)))
    times = [e[0] for e in events if e[1] in DEFAULT_STREAMS]       # the replay's own timeline
    if not times:
        raise ValueError('the recording is empty')
    next_control = times[0]
    seen = 0
    for t, stream, item in events:
        if stream not in DEFAULT_STREAMS:
            if observer is not None:
                observer(t, stream, item, stack)
            continue
        seen += 1
        # Run pending ticks with only data available at that tick. A message
        # after a long silence must not retroactively authorize motion during it.
        while next_control < t - 1e-9:
            if stack.ekf.ready:
                log['cmd_t'].append(next_control)
                log['cmd'].append(stack.control(next_control))
            next_control += CONTROL_PERIOD
        if stream == 'odom':
            stamp = float(item['stamp'])
            accepted = stack.on_odom(item['pose'], stamp, arrival=t)
            if accepted and no_camera and not stack.ekf.ready:
                stack.ekf.reset(item['pose'], ODOM_ONLY_COV)
            reference = reference_states.get(stamp)
            if accepted and reference is not None and stack.ekf.ready:
                position_errors.append(np.sum((stack.ekf.x[:2] - reference[:2]) ** 2))
        elif stream == 'fix':
            log['fixes'].append(np.asarray(item['pose'])[:2])
            stack.on_fix(item['pose'], item['cov'], float(item['stamp']), arrival=t)
        elif stream == 'scan':
            stack.on_scan(item['ranges'], rec.scan_angle_min, rec.scan_angle_increment,
                          rec.scan_range_min, rec.scan_range_max, stamp=float(item['stamp']), arrival=t)
        elif stream == 'grid':
            stack.on_grid(item['data'], rec.grid_resolution, rec.grid_origin)
        elif stream == 'goal' and recorded_goals:
            stack.goal = item['xy'] if np.isfinite(item['xy']).all() else None
            stack.done = False
            if stack.goal is None:
                stack.cells = stack.points = None
                stack.ctrl.set_path(None)
            else:
                stack.replan()
        if observer is not None:
            observer(t, stream, item, stack)

        last_at_t = seen == len(times) or times[seen] > t
        if not last_at_t:
            continue                       # finish every message that arrived at t first
        if stack.ekf.ready:
            log['t'].append(t)
            log['est'].append(stack.ekf.x.copy())
        if next_control <= t + 1e-9:
            if stack.ekf.ready:
                log['cmd_t'].append(next_control)
                log['cmd'].append(stack.control(next_control))
            next_control += CONTROL_PERIOD

    est = np.array(log['est']).reshape(-1, 3)
    est_rms = math.nan
    if rec.count('truth') and len(est):
        truth_t = rec.array('truth', 't')
        truth = rec.array('truth', 'pose')
        log['truth'] = truth
        at = np.array([np.interp(log['t'], truth_t, truth[:, k]) for k in range(2)]).T
        est_rms = float(np.sqrt(np.mean(np.sum((est[:, :2] - at) ** 2, axis=1))))

    scene = {k: meta[k] for k in ('arena', 'boxes', 'eye', 'start') if k in meta}
    scene['goal'] = None if stack.goal is None else list(stack.goal)
    duration = times[-1] - times[0]
    return dict(
        scene=scene, log=log, path=stack.points, grid=stack.grid, stack=stack,
        marks=marked_points(stack) if stack.grid is not None else None,
        success=None, time=duration, est_rms=est_rms, odom_only=ekf_inputs == 'odom',
        live_state_rms=float(np.sqrt(np.mean(position_errors))) if position_errors else None,
        live_state_count=len(position_errors), live_maps=map_counts,
        replans=stack.replans, fixes_used=stack.accepted, fixes_gated=stack.rejected,
        status={'odom': 'odometry only', 'camera': 'camera only', 'full': 'replayed'}[ekf_inputs],
        title=f"replay ({meta.get('source', 'recording')}"
              f"{', ' + meta['scenario'] if 'scenario' in meta else ''}) / {controller}",
    )


def compare_commands(rec, result):
    """RMS difference between the recorded and the replayed commands, or None."""
    if result['scene']['goal'] is None or not rec.count('cmd') or not result['log']['cmd']:
        return None
    t_rec = rec.array('cmd', 't')
    c_rec = rec.array('cmd', 'cmd')
    t_new = np.asarray(result['log']['cmd_t'])
    c_new = np.array([c if c is not None else (0.0, 0.0) for c in result['log']['cmd']])
    at = np.array([np.interp(t_new, t_rec, c_rec[:, k]) for k in range(2)]).T
    return np.sqrt(np.mean((c_new - at) ** 2, axis=0))


def checkpoint_rms(log, filename):
    """Measure RMS position error at CSV checkpoints t,x,y in recording seconds/metres."""
    with open(filename, newline='', encoding='utf-8-sig') as handle:
        rows = [(float(row['t']), float(row['x']), float(row['y']))
                for row in csv.DictReader(handle)]
    if not rows or not np.all(np.isfinite(rows)):
        raise ValueError('checkpoints must contain finite t,x,y measurements')
    t, x, y = np.asarray(rows).T
    timeline = np.asarray(log['t'])
    if not len(timeline) or np.any((t < timeline[0]) | (t > timeline[-1])):
        raise ValueError('every checkpoint must be within the estimated part of the recording')
    est = np.asarray(log['est'])
    error = (np.interp(t, timeline, est[:, 0]) - x) ** 2 + (np.interp(t, timeline, est[:, 1]) - y) ** 2
    return float(np.sqrt(error.mean())), len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('recording', help='.npz from run_sim.py --record or bag_to_recording.py')
    parser.add_argument('--controller', default='pure_pursuit', choices=sorted(CONTROLLERS))
    parser.add_argument('--goal', type=float, nargs=2, metavar=('X', 'Y'),
                        help="goal in world (default: the recording's)")
    parser.add_argument('--no-recovery', action='store_true')
    parser.add_argument('--laser', nargs=3, type=float, default=(0., 0., 0.),
                        metavar=('X', 'Y', 'YAW'), help='laser pose in the base, metres and radians')
    parser.add_argument('--v-cruise', type=float, default=0.18, help='recorded cruise speed (m/s)')
    parser.add_argument('--robot-radius', type=float, default=0.105, help='planning radius in metres')
    parser.add_argument('--margin', type=float, default=0.075, help='planning margin in metres')
    parser.add_argument('--require-lidar-clearance', action='store_true',
                        help='plan only through confirmed free space, as in the matching launch mode')
    parser.add_argument('--no-lidar', action='store_true')
    parser.add_argument('--ekf-inputs', choices=['full', 'odom', 'camera'],
                        help='use all sensors, odometry after the first fix, or camera fixes only')
    parser.add_argument('--scan-matching', action=argparse.BooleanOptionalAction,
                        help="default: as the recording was made")
    parser.add_argument('--plot', metavar='FILE', help='save the run_sim picture of the replay')
    parser.add_argument('--checkpoints', metavar='CSV', help='measured t,x,y points to score')
    args = parser.parse_args()

    rec = Recording.load(args.recording)
    result = replay(rec, args.controller, args.goal, recovery=not args.no_recovery,
                    use_lidar=not args.no_lidar, scan_matching=args.scan_matching,
                    ekf_inputs=args.ekf_inputs, laser=args.laser, v_cruise=args.v_cruise,
                    robot_radius=args.robot_radius, margin=args.margin,
                    require_lidar_clearance=args.require_lidar_clearance)
    counts = ', '.join(f'{rec.count(s)} {s}' for s in ('odom', 'scan', 'fix', 'grid', 'cmd'))
    print(f"{args.recording}: {result['time']:.1f} s, {counts}")
    if not rec.count('fix'):
        print('no camera fixes: odometry only, world = odometry frame')
    if result['scene']['goal'] is None:
        print('No goal recorded. Supply --goal X Y to replay navigation and compare commands.')
    if rec.count('state'):
        n = result['live_state_count']
        rms = result['live_state_rms']
        print(f'Live /state: {n}/{rec.count("state")} matching stamps' +
              (f', position RMS difference {100 * rms:.2f} cm' if n else ''))
    if rec.count('lidar_map'):
        maps = result['live_maps']
        print(f'Live /lidar_map: {maps["matched"]}/{rec.count("lidar_map")} matching scans' +
              (f', {100 * maps["different"] / maps["cells"]:.2f}% different cells'
               if maps['cells'] else ''))
    print(f"replans={result['replans']}  fixes={result['fixes_used']}"
          f"(+{result['fixes_gated']} gated)"
          + (f"  ekf_rms={100 * result['est_rms']:.1f}cm" if np.isfinite(result['est_rms']) else ''))
    diff = compare_commands(rec, result)
    if diff is not None:
        print(f'replayed vs recorded commands: RMS difference v {diff[0]:.3f} m/s, '
              f'w {diff[1]:.3f} rad/s')
    if args.checkpoints:
        try:
            error, count = checkpoint_rms(result['log'], args.checkpoints)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        print(f'checkpoint RMS position error: {error * 100:.2f} cm ({count} points)')
    if args.plot:
        save_plot(result, args.plot)
        print(f'saved {args.plot}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
