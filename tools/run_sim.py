"""Run the whole loop with no ROS installed: simulator -> EKF -> costmap -> A* -> controller.

    python tools/run_sim.py                                   # one run of the 'realistic' scenario
    python tools/run_sim.py --scenario replan --plot run.png  # save a picture (needs matplotlib)
    python tools/run_sim.py --runs 10 --controller feedback_lin
    python tools/run_sim.py --record run.npz                  # save the sensor data for replay.py

This is the same wiring as the ROS launch file, in one process (see stack.py),
so it is the quickest way to try a change to any of the pure-Python modules.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from stack import CONTROL_PERIOD, ROOT, SCAN_MATCHING, Stack  # noqa: E402  (also sets up the package paths)
from recording import Recording  # noqa: E402
from eye_control.controllers import CONTROLLERS  # noqa: E402
from eye_estimation.head_tracker import HeadTracker, load_anchors  # noqa: E402
from eye_planning.costmap import marked  # noqa: E402
from eye_sim.scenarios import SCENARIOS  # noqa: E402
from eye_sim.simulator import SimConfig, Simulator  # noqa: E402

SUCCESS_RADIUS = 0.10              # m, the Floor-tier criterion
HEAD_PERIOD = 0.1                  # 10 Hz, same as head_tracker_node
TAGS = os.path.join(ROOT, 'src', 'eye_perception', 'config', 'tags.yaml')


def distance_to_path(path, p):
    """Shortest distance from point p to a controllers.Path polyline."""
    if len(path.pts) < 2:
        return float(np.hypot(*(path.pts[0] - p)))
    s = path.project(np.asarray(p, dtype=float), 0.0, back=math.inf, ahead=math.inf)
    return float(np.hypot(*(path.point(s) - p)))


def build_config(scenario, overrides=None):
    spec = dict(SCENARIOS[scenario])
    for key, value in (overrides or {}).items():
        spec[key] = {**spec.get(key, {}), **value} if isinstance(value, dict) else value
    return SimConfig.from_dict(spec)


def scene_of(sim):
    """What a plot needs to draw the arena, from a live simulator. Also stored in recordings."""
    eye = sim.eye
    return dict(
        arena=[sim.world.width, sim.world.height],
        boxes=[dict(name=b.name, cx=b.cx, cy=b.cy, w=b.w, h=b.h, visible=b.visible, label=b.label)
               for b in sim.world.boxes.values()],
        eye=dict(x=eye.p.x, y=eye.p.y, height=eye.p.height, axis=eye.axis,
                 hfov=eye.p.hfov, range_max=eye.p.range_max),
        start=list(sim.cfg.start), goal=list(sim.cfg.goal))


def run(scenario='realistic', controller='pure_pursuit', seed=0, timeout=120.0,
        use_lidar=True, overrides=None, recovery=True, record=False, tracker=False,
        scan_matching=SCAN_MATCHING, ekf_inputs='full', margin=0.075,
        require_lidar_clearance=False):
    """One closed-loop run. Returns a dict of metrics plus the logged trajectories.

    `tracker`: turn the head with HeadTracker (what head_tracker_node runs) instead of the
    simulator's built-in 'auto' head.
    `ekf_inputs`: what the pose estimate is made of, for the ablation (tools/ablation.py):
    'full', 'odom' (first camera fix, then odometry alone) or 'camera' (no odometry).
    """
    cfg = build_config(scenario, overrides)
    next_head, v_odom = 0.0, 0.0
    if tracker:
        cfg.eye.mode = 'commanded'
        head = HeadTracker(deadband=cfg.eye.deadband, limit=cfg.eye.pan_limit,
                           anchors=load_anchors(TAGS), view=cfg.eye.hfov)
        anchors = np.array(head.anchors)
    sim = Simulator(cfg, seed)
    stack = Stack(cfg.goal, controller, robot_radius=cfg.robot.radius, use_lidar=use_lidar,
                  recovery=recovery, scan_matching=scan_matching, ekf_inputs=ekf_inputs,
                  margin=margin, require_lidar_clearance=require_lidar_clearance)
    rec = Recording(meta=dict(source='simulator', scenario=scenario, seed=seed,
                              controller=controller, scan_matching=scan_matching,
                              ekf_inputs=ekf_inputs, robot_radius=cfg.robot.radius, margin=margin,
                              require_lidar_clearance=require_lidar_clearance)) if record else None

    cmd, next_control, reached_at = None, 0.0, None
    next_camera = 0.0
    replans_seen, new_paths = 0, []          # when each new path came out of the planner
    log = dict(t=[], truth=[], est=[], fixes=[], pan=[], cmd_t=[], cmd=[], track_err=[])
    min_clearance = math.inf

    while sim.t < timeout:
        out = sim.step(cmd)
        cmd = None

        if out.odom is not None:
            v_odom = out.odom.v
            stack.on_odom(out.odom.pose, out.odom.stamp, arrival=out.t)
            if rec is not None:
                rec.add('odom', out.t, stamp=out.odom.stamp,
                        pose=out.odom.pose, twist=(out.odom.v, out.odom.w))
                rec.add('truth', out.t, pose=out.truth)
        for fix in out.fixes:
            if tracker:
                head.on_fix(sim.t)
            log['fixes'].append(fix.pose[:2])
            stack.on_fix(fix.pose, fix.cov, fix.stamp, arrival=out.t)
            if rec is not None:
                rec.add('fix', out.t, stamp=fix.stamp, pose=fix.pose, cov=fix.cov)
        if out.scan is not None:
            stack.on_scan(out.scan.ranges, range_min=cfg.lidar.range_min,
                          range_max=cfg.lidar.range_max, stamp=out.scan.stamp, arrival=out.t)
            if rec is not None:
                rec.add('scan', out.t, stamp=out.scan.stamp, ranges=out.scan.ranges)
        if out.grid is not None:
            stack.on_grid(out.grid.data, out.grid.resolution, out.grid.origin)
            if rec is not None:
                rec.add('grid', out.t, stamp=out.grid.stamp, data=out.grid.data)
        if stack.replans != replans_seen:
            replans_seen = stack.replans
            if stack.points is not None:         # a replan that found no route is not a new path
                new_paths.append(out.t)

        if tracker and sim.t >= next_head:
            next_head += HEAD_PERIOD
            eye = sim.eye
            if eye.in_view(anchors).any():         # perception only publishes the camera pose then
                head.on_camera(sim.t, eye.axis)
            sim.eye.pan_cmd = head.update(sim.t, stack.ekf.x if stack.ekf.ready else None,
                                          v_odom, eye.xy)

        if rec is not None and sim.t >= next_camera:         # for the field map's view wedge
            next_camera += HEAD_PERIOD
            rec.add('camera', out.t, pose=(*sim.eye.xy, sim.eye.axis))

        control_due = sim.t >= next_control - 1e-9
        if control_due:
            next_control += CONTROL_PERIOD
        if stack.ekf.ready and control_due:
            cmd = stack.control(sim.t)
            log['cmd_t'].append(sim.t)
            log['cmd'].append(cmd)
            if stack.ctrl.path is not None:
                log['track_err'].append(distance_to_path(stack.ctrl.path, out.truth[:2]))
            if rec is not None:
                rec.add('cmd', sim.t, cmd=cmd)
            if stack.done:
                reached_at = sim.t
                break

        min_clearance = min(min_clearance,
                            sim.world.clearance(*out.truth[:2]) - cfg.robot.radius)
        log['t'].append(out.t)
        log['truth'].append(out.truth)
        log['est'].append(stack.ekf.x.copy() if stack.ekf.ready else np.full(3, np.nan))
        log['pan'].append(out.pan)

    truth = np.array(log['truth'])
    est = np.array(log['est'])
    err = np.hypot(*(est[:, :2] - truth[:, :2]).T)
    final_error = float(np.hypot(*(sim.robot.pose[:2] - np.asarray(cfg.goal))))
    scene = scene_of(sim)
    if rec is not None:
        rec.meta.update(scene)
        rec.grid_resolution = cfg.eye.grid_resolution
        rec.scan_range_min = cfg.lidar.range_min
        rec.scan_range_max = cfg.lidar.range_max
    return dict(
        scenario=scenario, controller=controller, seed=seed,
        success=bool(reached_at is not None and final_error < SUCCESS_RADIUS
                     and not sim.robot.collided),
        time=sim.t, final_error=final_error,
        est_rms=float(np.sqrt(np.nanmean(err ** 2))),
        min_clearance=float(min_clearance), collided=sim.robot.collided,
        replans=stack.replans, replan_delay=replan_delays(cfg.events, new_paths),
        fixes_used=stack.accepted, fixes_gated=stack.rejected,
        resets=stack.resets, recoveries=stack.recovery.count if stack.recovery else 0,
        **command_metrics(log),
        log=log, sim=sim, stack=stack, path=stack.points, scene=scene, recording=rec,
        title=f"{scenario} / {controller} / seed {seed}",
    )


def replan_delays(events, new_paths):
    """Seconds from each move_box event to the next new path (SPEC 9), in event order. An event no
    path follows is left out, so the list is empty for a scenario without one."""
    delays = []
    for moved in (e['t'] for e in events if 'move_box' in e):
        later = [t for t in new_paths if t > moved + 1e-6]
        if later:
            delays.append(later[0] - moved)
    return delays


def command_metrics(log):
    """Path-tracking error and smoothness, for comparing controllers (tools/compare_controllers.py)."""
    track = np.asarray(log['track_err'])
    cmds = np.asarray([c for c in log['cmd'] if c is not None], dtype=float).reshape(-1, 2)
    if len(cmds) > 2:
        dv, dw = (np.diff(cmds, axis=0) / CONTROL_PERIOD).T
        jerk_v, jerk_w = float(np.sqrt(np.mean(dv ** 2))), float(np.sqrt(np.mean(dw ** 2)))
    else:
        jerk_v = jerk_w = 0.0
    return dict(track_rms=float(np.sqrt(np.mean(track ** 2))) if len(track) else math.nan,
                track_max=float(track.max()) if len(track) else math.nan,
                accel_rms=jerk_v, alpha_rms=jerk_w)


def draw(ax, result, legend=True):
    """Draw one run (live or replayed) onto a matplotlib axis."""
    from matplotlib.patches import Rectangle, Wedge

    scene, log = result['scene'], result['log']
    est = np.array(log['est']).reshape(-1, 3)
    truth = np.array(log['truth']).reshape(-1, 3)
    if scene.get('arena'):
        ax.add_patch(Rectangle((0, 0), *scene['arena'], fill=False, lw=1.5))
    if not scene.get('boxes') and result.get('grid') is not None:
        grid = result['grid']
        ny, nx = grid.data.shape
        x0, y0 = grid.origin
        extent = (x0, x0 + nx * grid.resolution, y0, y0 + ny * grid.resolution)
        shown = np.where(grid.data == 100, 1.0, np.where(grid.data == 0, 0.0, 0.35))
        ax.imshow(shown, origin='lower', extent=extent, cmap='Greys', vmin=0, vmax=1.6,
                  interpolation='nearest')
    for box in scene.get('boxes', []):
        x0, y0 = box['cx'] - box['w'] / 2, box['cy'] - box['h'] / 2
        if box.get('visible', True):
            ax.add_patch(Rectangle((x0, y0), box['w'], box['h'], color='0.35'))
            ax.text(box['cx'], box['cy'], box['name'], color='w', ha='center', va='center',
                    fontsize=8)
        else:
            ax.add_patch(Rectangle((x0, y0), box['w'], box['h'], fill=False, hatch='///',
                                   color='tab:red', lw=1))
            ax.text(box['cx'], box['cy'], f"{box['name']}\n(eye misses it)", color='tab:red',
                    ha='center', va='center', fontsize=7)
    marks = result.get('marks')
    if marks is not None and len(marks):
        ax.plot(marks[:, 0], marks[:, 1], 'x', color='tab:red', ms=4, label='LiDAR marks (recovery)')
    if len(log['fixes']):
        fixes = np.array(log['fixes'])
        ax.plot(fixes[:, 0], fixes[:, 1], '.', color='tab:orange', ms=2, alpha=0.5,
                label='camera fixes')
    if result.get('path'):
        path = np.array(result['path'])
        ax.plot(path[:, 0], path[:, 1], '--', color='tab:green', lw=1, label='last plan')
    if len(truth):
        ax.plot(truth[:, 0], truth[:, 1], color='k', lw=2, label='true path')
    if len(est):
        ax.plot(est[:, 0], est[:, 1], color='tab:blue', lw=1, label='EKF estimate')
    if scene.get('start'):
        ax.plot(*scene['start'][:2], 'go', ms=9, label='start')
    if scene.get('goal') is not None:
        ax.plot(*scene['goal'][:2], 'r*', ms=14, label='goal')
    eye = scene.get('eye')
    if eye:
        half = math.degrees(eye['hfov'] / 2)
        ax.add_patch(Wedge((eye['x'], eye['y']), eye['range_max'],
                           math.degrees(eye['axis']) - half, math.degrees(eye['axis']) + half,
                           color='tab:blue', alpha=0.07))
        ax.plot(eye['x'], eye['y'], 's', color='tab:blue', ms=9, label='Reachy')
    ax.set_aspect('equal')
    if scene.get('arena'):
        ax.set_xlim(-0.3, scene['arena'][0] + 0.3)
        ax.set_ylim(min(eye['y'] if eye else 0, 0) - 0.3, scene['arena'][1] + 0.3)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    if legend:
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8)


def save_plot(result, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6.5))
    draw(ax, result)
    status = result.get('status') or ('reached' if result['success'] else 'FAILED')
    detail = f", EKF RMS {100 * result['est_rms']:.1f} cm" if np.isfinite(result['est_rms']) else ''
    ax.set_title(f"{result['title']}: {status} in {result['time']:.1f} s{detail}")
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def summary_line(r):
    return (f"{'ok  ' if r['success'] else 'FAIL'} "
            f"t={r['time']:5.1f}s  goal_err={100 * r['final_error']:4.1f}cm  "
            f"ekf_rms={100 * r['est_rms']:4.1f}cm  clearance={100 * r['min_clearance']:4.1f}cm  "
            f"replans={r['replans']}  fixes={r['fixes_used']}(+{r['fixes_gated']} gated)"
            + (f"  replan_delay={np.mean(r['replan_delay']):.2f}s" if r.get('replan_delay') else '')
            + (f"  resets={r['resets']}" if r['resets'] else '')
            + (f"  recoveries={r['recoveries']}" if r['recoveries'] else '')
            + ('  COLLIDED' if r['collided'] else ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--scenario', default='realistic', choices=sorted(SCENARIOS))
    parser.add_argument('--controller', default='pure_pursuit', choices=sorted(CONTROLLERS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--runs', type=int, default=1, help='repeat with seeds seed..seed+runs-1')
    parser.add_argument('--height', type=float, help='camera height above the floor (m)')
    parser.add_argument('--no-lidar', action='store_true',
                        help='disable the LiDAR: speed scaling and the costmap layer')
    parser.add_argument('--scan-matching', action=argparse.BooleanOptionalAction, default=SCAN_MATCHING,
                        help='correct the EKF with LiDAR scan matching (needs the LiDAR layer)')
    parser.add_argument('--no-recovery', action='store_true', help='disable the stuck recovery')
    parser.add_argument('--margin', type=float, default=0.075, help='extra planning clearance in metres')
    parser.add_argument('--require-lidar-clearance', action='store_true',
                        help='plan through observed space only')
    parser.add_argument('--tracker', action='store_true',
                        help="turn the head with head_tracker.py instead of the simulator's own")
    parser.add_argument('--plot', metavar='FILE', help='save a picture of the last run')
    parser.add_argument('--record', metavar='FILE', help='save the last run for tools/replay.py')
    args = parser.parse_args()

    overrides = {'eye': {'height': args.height}} if args.height is not None else None
    results = []
    for seed in range(args.seed, args.seed + args.runs):
        r = run(args.scenario, args.controller, seed, use_lidar=not args.no_lidar,
                overrides=overrides, recovery=not args.no_recovery, record=bool(args.record),
                tracker=args.tracker, scan_matching=args.scan_matching, margin=args.margin,
                require_lidar_clearance=args.require_lidar_clearance)
        results.append(r)
        print(f'seed {seed}: {summary_line(r)}')
    if args.runs > 1:
        print(f"{sum(r['success'] for r in results)}/{args.runs} runs reached the goal "
              f"within {100 * SUCCESS_RADIUS:.0f} cm without a collision")
    if args.plot:
        last = results[-1]
        last['marks'] = marked_points(last['stack'])
        save_plot(last, args.plot)
        print(f'saved {args.plot}')
    if args.record:
        results[-1]['recording'].save(args.record)
        print(f'saved {args.record}')
    return 0 if all(r['success'] for r in results) else 1


def marked_points(stack):
    """Centres of the cells the recovery has marked as blocked and that still count, for plots."""
    marks = marked(stack.marks, stack.now, stack.mark_lifetime)
    if marks is None or not marks.any():
        return None
    iy, ix = np.nonzero(marks)
    return np.array([stack.grid.to_world(i, j) for i, j in zip(ix, iy)])


if __name__ == '__main__':
    sys.exit(main())
