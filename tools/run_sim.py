"""Run the whole loop with no ROS installed: simulator -> EKF -> costmap -> A* -> controller.

    python tools/run_sim.py                                   # one run of the 'realistic' scenario
    python tools/run_sim.py --scenario replan --plot run.png  # save a picture (needs matplotlib)
    python tools/run_sim.py --runs 10 --controller feedback_lin

This is the same wiring as the ROS launch file, in one process, so it is the
quickest way to try a change to any of the pure-Python modules.
"""
import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _pkg in ('eye_sim', 'eye_control', 'eye_estimation', 'eye_planning'):
    sys.path.insert(0, os.path.join(ROOT, 'src', _pkg))

import numpy as np  # noqa: E402

from eye_control.controllers import CONTROLLERS  # noqa: E402
from eye_control.safety import forward_clearance, speed_scale  # noqa: E402
from eye_estimation.ekf import PoseEKF, odom_delta  # noqa: E402
from eye_planning.astar import path_blocked, plan  # noqa: E402
from eye_planning.costmap import Grid, build_cost, remember  # noqa: E402
from eye_sim.scenarios import SCENARIOS  # noqa: E402
from eye_sim.simulator import SimConfig, Simulator  # noqa: E402

CONTROL_PERIOD = 0.05              # 20 Hz, same as the labs
SUCCESS_RADIUS = 0.10              # m, the Floor-tier criterion


def run(scenario='realistic', controller='pure_pursuit', seed=0, timeout=120.0,
        use_lidar=True, overrides=None):
    """One closed-loop run. Returns a dict of metrics plus the logged trajectories."""
    spec = dict(SCENARIOS[scenario])
    for key, value in (overrides or {}).items():
        spec[key] = {**spec.get(key, {}), **value} if isinstance(value, dict) else value
    cfg = SimConfig.from_dict(spec)
    sim = Simulator(cfg, seed)
    ekf = PoseEKF()
    ctrl = CONTROLLERS[controller]()
    goal = np.array(cfg.goal, dtype=float)

    memory = cells = points = prev_odom = cmd = None
    scale, next_control = 1.0, 0.0
    replans = accepted = rejected = 0
    reached_at = None
    log = dict(t=[], truth=[], est=[], fixes=[], pan=[])
    min_clearance = math.inf

    while sim.t < timeout:
        out = sim.step(cmd)
        cmd = None

        if out.odom is not None:
            if prev_odom is not None and ekf.ready:
                ekf.predict(odom_delta(prev_odom, out.odom.pose))
            prev_odom = out.odom.pose
        for fix in out.fixes:
            log['fixes'].append(fix.pose[:2])
            if not ekf.ready:
                ekf.reset(fix.pose, fix.cov)
            elif ekf.update(fix.pose, fix.cov, fix.stamp):
                accepted += 1
            else:
                rejected += 1
        if out.scan is not None and use_lidar:
            scale = speed_scale(forward_clearance(out.scan.ranges))

        if out.grid is not None and ekf.ready:
            memory = remember(memory, out.grid.data)
            grid = Grid(memory, out.grid.resolution, out.grid.origin)
            blocked, cost = build_cost(grid, robot_radius=cfg.robot.radius)
            if cells is None or path_blocked(cells, blocked):
                cells, points = plan(grid, blocked, cost, ekf.x[:2], goal)
                ctrl.set_path(points)
                replans += 1

        if ekf.ready and sim.t >= next_control:
            next_control += CONTROL_PERIOD
            v, w, done = ctrl.compute(ekf.x, scale)
            cmd = (v, w)
            if done and ctrl.path is not None:
                reached_at = sim.t
                break

        min_clearance = min(min_clearance,
                            sim.world.clearance(*out.truth[:2]) - cfg.robot.radius)
        log['t'].append(out.t)
        log['truth'].append(out.truth)
        log['est'].append(ekf.x.copy() if ekf.ready else np.full(3, np.nan))
        log['pan'].append(out.pan)

    truth = np.array(log['truth'])
    est = np.array(log['est'])
    err = np.hypot(*(est[:, :2] - truth[:, :2]).T)
    final_error = float(np.hypot(*(sim.robot.pose[:2] - goal)))
    return dict(
        scenario=scenario, controller=controller, seed=seed,
        success=bool(reached_at is not None and final_error < SUCCESS_RADIUS
                     and not sim.robot.collided),
        time=sim.t, final_error=final_error,
        est_rms=float(np.sqrt(np.nanmean(err ** 2))),
        min_clearance=float(min_clearance), collided=sim.robot.collided,
        replans=replans, fixes_used=accepted, fixes_gated=rejected,
        log=log, sim=sim, path=points,
    )


def save_plot(result, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Wedge

    sim, log = result['sim'], result['log']
    truth, est = np.array(log['truth']), np.array(log['est'])
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.add_patch(Rectangle((0, 0), sim.world.width, sim.world.height, fill=False, lw=1.5))
    for box in sim.world.boxes.values():
        x0, y0, _, _ = box.bounds
        ax.add_patch(Rectangle((x0, y0), box.w, box.h, color='0.35'))
        ax.text(box.cx, box.cy, box.name, color='w', ha='center', va='center', fontsize=8)
    if log['fixes']:
        fixes = np.array(log['fixes'])
        ax.plot(fixes[:, 0], fixes[:, 1], '.', color='tab:orange', ms=2, alpha=0.5,
                label='camera fixes')
    if result['path']:
        path = np.array(result['path'])
        ax.plot(path[:, 0], path[:, 1], '--', color='tab:green', lw=1, label='last plan')
    ax.plot(truth[:, 0], truth[:, 1], color='k', lw=2, label='true path')
    ax.plot(est[:, 0], est[:, 1], color='tab:blue', lw=1, label='EKF estimate')
    ax.plot(*sim.cfg.start[:2], 'go', ms=9, label='start')
    ax.plot(*sim.cfg.goal, 'r*', ms=14, label='goal')
    eye = sim.eye
    half = math.degrees(eye.p.hfov / 2)
    ax.add_patch(Wedge(eye.xy, eye.p.range_max, math.degrees(eye.axis) - half,
                       math.degrees(eye.axis) + half, color='tab:blue', alpha=0.07))
    ax.plot(*eye.xy, 's', color='tab:blue', ms=9, label='Reachy')
    ax.set_aspect('equal')
    ax.set_xlim(-0.3, sim.world.width + 0.3)
    ax.set_ylim(min(eye.p.y, 0) - 0.3, sim.world.height + 0.3)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(f"{result['scenario']} / {result['controller']} / seed {result['seed']}: "
                 f"{'reached' if result['success'] else 'FAILED'} in {result['time']:.1f} s, "
                 f"EKF RMS {100 * result['est_rms']:.1f} cm")
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--scenario', default='realistic', choices=sorted(SCENARIOS))
    parser.add_argument('--controller', default='pure_pursuit', choices=sorted(CONTROLLERS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--runs', type=int, default=1, help='repeat with seeds seed..seed+runs-1')
    parser.add_argument('--height', type=float, help='camera height above the floor (m)')
    parser.add_argument('--no-lidar', action='store_true', help='disable LiDAR speed scaling')
    parser.add_argument('--plot', metavar='FILE', help='save a picture of the last run')
    args = parser.parse_args()

    overrides = {'eye': {'height': args.height}} if args.height is not None else None
    results = []
    for seed in range(args.seed, args.seed + args.runs):
        r = run(args.scenario, args.controller, seed, use_lidar=not args.no_lidar,
                overrides=overrides)
        results.append(r)
        print(f"seed {seed}: {'ok  ' if r['success'] else 'FAIL'} "
              f"t={r['time']:5.1f}s  goal_err={100 * r['final_error']:4.1f}cm  "
              f"ekf_rms={100 * r['est_rms']:4.1f}cm  clearance={100 * r['min_clearance']:4.1f}cm  "
              f"replans={r['replans']}  fixes={r['fixes_used']}(+{r['fixes_gated']} gated)"
              f"{'  COLLIDED' if r['collided'] else ''}")
    if args.runs > 1:
        print(f"{sum(r['success'] for r in results)}/{args.runs} runs reached the goal "
              f"within {100 * SUCCESS_RADIUS:.0f} cm without a collision")
    if args.plot:
        save_plot(results[-1], args.plot)
        print(f'saved {args.plot}')
    return 0 if all(r['success'] for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())
