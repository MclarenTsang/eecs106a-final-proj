"""What each input to the pose estimate is worth (C5). Figure for the website.

    python tools/ablation.py                          # 10 seeds, two scenarios, about a minute
    python tools/ablation.py --seeds 2 --out /tmp/quick.png

Every case drives on its own estimate, so a bad estimate can also stop the robot. Cases:

  full              camera fixes + odometry + LiDAR scan matching (the default stack)
  no scan matching  camera fixes + odometry
  odometry only     the first camera fix, then odometry alone
  camera only       every fix replaces the estimate; no odometry
  no LiDAR          camera fixes + odometry, and no LiDAR at all (no slow-down, no costmap layer)

Prints a table and saves docs/img/ablation_sim.png: the estimate's RMS position error per case
(mean and spread over the seeds, runs that reached the goal under each bar) and the position
error over time for seed 0. A run that does not reach the goal lasts until the timeout, so its
RMS counts the whole time the robot sat there with a stale estimate.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import run_sim  # noqa: E402

SCENARIOS = ('realistic', 'occlusion')
CASES = {                              # label, run_sim.run arguments
    'full': ('full', {}),
    'no_match': ('no scan\nmatching', dict(scan_matching=False)),
    'odom': ('odometry\nonly', dict(ekf_inputs='odom')),
    'camera': ('camera\nonly', dict(ekf_inputs='camera')),
    'no_lidar': ('no LiDAR', dict(use_lidar=False)),
}
COLOURS = dict(zip(CASES, ('tab:blue', 'tab:cyan', 'tab:orange', 'tab:red', 'tab:green')))
FLOOR_CM = 0.1                         # bottom of the log axes: below any error we measure
TIME_SHOWN = 35.0                      # s; runs that reach the goal take ~22 s, a stalled one is
                                       # flat until the 120 s timeout and would squash the rest


def one(job):
    scenario, case, seed = job
    r = run_sim.run(scenario, seed=seed, **CASES[case][1])
    truth, est = np.array(r['log']['truth']), np.array(r['log']['est'])
    err = np.hypot(*(est[:, :2] - truth[:, :2]).T)
    return dict(scenario=scenario, case=case, seed=seed, est_rms=r['est_rms'], success=r['success'],
                t=np.array(r['log']['t']) if seed == 0 else None, err=err if seed == 0 else None)


def run_all(scenarios, seeds, workers=None):
    jobs = [(s, c, k) for s in scenarios for c in CASES for k in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, jobs))


def summarise(rows, scenario, case):
    mine = [r for r in rows if r['scenario'] == scenario and r['case'] == case]
    rms = np.array([r['est_rms'] for r in mine])
    return dict(n=len(mine), ok=sum(r['success'] for r in mine), rms=rms,
                mean=float(rms.mean()), std=float(rms.std()))


def print_table(rows, scenarios):
    print(f"{'scenario':<10} {'case':<17} {'reached':>8}  {'est RMS cm (mean ± std)':>24}")
    for s in scenarios:
        for key, (label, _) in CASES.items():
            m = summarise(rows, s, key)
            print(f"{s:<10} {label.replace(chr(10), ' '):<17} {m['ok']:>3}/{m['n']:<4}  "
                  f"{100 * m['mean']:>14.2f} ± {100 * m['std']:.2f}")


def save_figure(rows, scenarios, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(scenarios), 2, figsize=(13, 4.6 * len(scenarios)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1.2]))
    n_seeds = len({r['seed'] for r in rows})
    for (ax_bar, ax_time), scenario in zip(axes, scenarios):
        x = np.arange(len(CASES))
        stats = [summarise(rows, scenario, key) for key in CASES]
        means = np.array([100 * m['mean'] for m in stats])
        stds = np.array([100 * m['std'] for m in stats])
        lower = np.minimum(stds, 0.9 * means)    # a log axis cannot draw a bar down to zero
        ax_bar.bar(x, means, color=list(COLOURS.values()), alpha=0.8, yerr=[lower, stds],
                   capsize=4)
        for i, m in enumerate(stats):            # one dot per seed, and the mean as a number
            ax_bar.plot(np.full(m['n'], i) + np.linspace(-0.2, 0.2, m['n']), 100 * m['rms'], 'k.',
                        ms=3)
            top = max(100 * (m['mean'] + m['std']), 100 * m['rms'].max())
            ax_bar.text(i, top * 1.2, f"{100 * m['mean']:.2f}", ha='center', fontsize=9)
        ax_bar.set_yscale('log')
        ax_bar.set_ylim(FLOOR_CM, 200)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([f"{label}\n{m['ok']}/{m['n']} reached"
                                for (label, _), m in zip(CASES.values(), stats)], fontsize=8)
        ax_bar.set_ylabel('estimate RMS error (cm)')
        ax_bar.set_title(f'{scenario}: mean over {n_seeds} seeds, bars ± 1 std, dots = seeds',
                         fontsize=10)
        ax_bar.grid(axis='y', alpha=0.3)

        for key, (label, _) in CASES.items():
            r = next(r for r in rows if (r['scenario'], r['case'], r['seed']) ==
                     (scenario, key, 0))
            ax_time.plot(r['t'], 100 * r['err'], color=COLOURS[key], lw=1.2,
                         label=label.replace('\n', ' '))
        ax_time.set_yscale('log')
        ax_time.set_ylim(FLOOR_CM, 200)
        ax_time.set_xlim(0, min(ax_time.get_xlim()[1], TIME_SHOWN))
        ax_time.set_xlabel('time (s)')
        ax_time.set_ylabel('position error (cm)')
        ax_time.set_title(f'{scenario}: position error over time, seed 0', fontsize=10)
        ax_time.grid(alpha=0.3)
    axes[0, 1].legend(loc='lower right', fontsize=8)
    fig.suptitle('Pose estimate ablation (simulator): the robot drives on each estimate.\n'
                 'A run that does not reach the goal counts until the 120 s timeout. '
                 f'Time axes stop at {TIME_SHOWN:.0f} s.', fontsize=11)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--seeds', type=int, default=10, help='seeds 0..N-1 per scenario and case')
    parser.add_argument('--workers', type=int, default=4, help='parallel simulation workers')
    parser.add_argument('--out', default=os.path.join(run_sim.ROOT, 'docs', 'img',
                                                      'ablation_sim.png'))
    args = parser.parse_args()

    if args.seeds < 1 or args.workers < 1:
        parser.error('seeds and workers must be positive')
    rows = run_all(SCENARIOS, range(args.seeds), workers=args.workers)
    print_table(rows, SCENARIOS)
    save_figure(rows, SCENARIOS, args.out)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
