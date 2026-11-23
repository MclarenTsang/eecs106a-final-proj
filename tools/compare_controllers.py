"""Pure pursuit against feedback linearization on the same courses (E3). Figure for the website.

    python tools/compare_controllers.py                       # 10 seeds per scenario, ~2 min
    python tools/compare_controllers.py --runs 3 --plot /tmp/quick.png

Each scenario is run with both controllers on the same seeds, so both see the
same noise. Prints a table and saves docs/img/controller_comparison.png:

  path error   distance from the true robot to the path it was given, RMS over the run
  time         start to goal
  smoothness   RMS change of the turn-rate command per second (rad/s^2). Lower is smoother.

Runs that fail count in the success column and are left out of the other three.
"""
import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import run_sim  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROLLERS = ('pure_pursuit', 'feedback_lin')
LABELS = {'pure_pursuit': 'pure pursuit', 'feedback_lin': 'feedback linearization'}
COLOURS = {'pure_pursuit': 'tab:blue', 'feedback_lin': 'tab:orange'}
SCENARIOS = ('floor', 'realistic', 'replan', 'occlusion', 'low_camera', 'stuck')
METRICS = ('success', 'time', 'track_rms', 'track_max', 'alpha_rms', 'accel_rms', 'min_clearance')


def one(job):
    scenario, controller, seed = job
    r = run_sim.run(scenario, controller, seed)
    return dict(scenario=scenario, controller=controller, seed=seed,
                **{k: r[k] for k in METRICS})


def run_all(scenarios, seeds, workers=None):
    jobs = [(s, c, k) for s in scenarios for c in CONTROLLERS for k in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, jobs))


def summarise(rows, scenario, controller):
    mine = [r for r in rows if r['scenario'] == scenario and r['controller'] == controller]
    ok = [r for r in mine if r['success']]
    out = dict(n=len(mine), ok=len(ok))
    for key in ('time', 'track_rms', 'track_max', 'alpha_rms', 'accel_rms', 'min_clearance'):
        values = np.array([r[key] for r in ok]) if ok else np.array([math.nan])
        out[key] = (float(np.mean(values)), float(np.std(values)))
    return out


def print_table(rows, scenarios):
    print(f"{'scenario':<11} {'controller':<13} {'ok':>5}  {'time s':>11}  {'path err cm':>12}  "
          f"{'max err cm':>10}  {'smooth rad/s2':>13}  {'clearance cm':>12}")
    for s in scenarios:
        for c in CONTROLLERS:
            m = summarise(rows, s, c)
            print(f"{s:<11} {c:<13} {m['ok']:>2}/{m['n']:<2}  "
                  f"{m['time'][0]:5.1f} ±{m['time'][1]:4.1f}  "
                  f"{100 * m['track_rms'][0]:5.1f} ±{100 * m['track_rms'][1]:4.1f}  "
                  f"{100 * m['track_max'][0]:10.1f}  "
                  f"{m['alpha_rms'][0]:6.2f} ±{m['alpha_rms'][1]:4.2f}  "
                  f"{100 * m['min_clearance'][0]:12.1f}")
    print('overall')
    for c in CONTROLLERS:
        ok = [r for r in rows if r['controller'] == c and r['success']]
        n = sum(r['controller'] == c for r in rows)
        print(f"  {c:<13} {len(ok)}/{n} reached the goal, "
              f"path error {100 * np.mean([r['track_rms'] for r in ok]):.1f} cm RMS, "
              f"time {np.mean([r['time'] for r in ok]):.1f} s, "
              f"smoothness {np.mean([r['alpha_rms'] for r in ok]):.2f} rad/s^2")


def save_figure(rows, scenarios, filename, example='realistic'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 8.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax_map = fig.add_subplot(grid[0, :2])
    ax_err = fig.add_subplot(grid[1, 0])
    ax_time = fig.add_subplot(grid[1, 1])
    ax_smooth = fig.add_subplot(grid[1, 2])
    ax_note = fig.add_subplot(grid[0, 2])

    # Top: both controllers on one course, same seed.
    first = None
    for c in CONTROLLERS:
        r = run_sim.run(example, c, seed=0)
        if first is None:
            run_sim.draw(ax_map, dict(r, path=None, log=dict(r['log'], est=[], fixes=[], truth=[])),
                         legend=False)
            first = r
        truth = np.array(r['log']['truth'])
        ax_map.plot(truth[:, 0], truth[:, 1], color=COLOURS[c], lw=2, label=LABELS[c])
    if first['path']:
        path = np.array(first['path'])
        ax_map.plot(path[:, 0], path[:, 1], '--', color='tab:green', lw=1, label='planned path')
    ax_map.legend(loc='lower right', fontsize=8)
    ax_map.set_title(f"'{example}' course, seed 0: where each controller drove")

    # Bottom: per-scenario means over successful runs.
    x = np.arange(len(scenarios))
    width = 0.38
    for i, c in enumerate(CONTROLLERS):
        stats = [summarise(rows, s, c) for s in scenarios]
        off = (i - 0.5) * width
        for ax, key, scale in ((ax_err, 'track_rms', 100), (ax_time, 'time', 1),
                               (ax_smooth, 'alpha_rms', 1)):
            ax.bar(x + off, [scale * m[key][0] for m in stats], width,
                   yerr=[scale * m[key][1] for m in stats], color=COLOURS[c], label=LABELS[c],
                   capsize=2)
        for j, m in enumerate(stats):
            if m['ok'] < m['n']:
                ax_time.text(j + off, 1, f"{m['ok']}/{m['n']}", ha='center', fontsize=7,
                             color='w', rotation=90)
    for ax, title, unit in ((ax_err, 'Path error (RMS)', 'cm'), (ax_time, 'Time to goal', 's'),
                            (ax_smooth, 'Turn-rate change (RMS)', 'rad/s²')):
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=30, ha='right', fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis='y', alpha=0.3)
    ax_err.legend(fontsize=8)

    n_seeds = len({r['seed'] for r in rows})
    lines = [f'{n_seeds} seeds per scenario,', 'same noise for both controllers.', '']
    for c in CONTROLLERS:
        ok = [r for r in rows if r['controller'] == c and r['success']]
        n = sum(r['controller'] == c for r in rows)
        lines += [LABELS[c], f'  reached goal  {len(ok)}/{n}',
                  f"  path error    {100 * np.mean([r['track_rms'] for r in ok]):.1f} cm",
                  f"  time          {np.mean([r['time'] for r in ok]):.1f} s",
                  f"  turn changes  {np.mean([r['alpha_rms'] for r in ok]):.2f} rad/s²", '']
    ax_note.axis('off')
    ax_note.text(0.0, 1.0, '\n'.join(lines), va='top', family='monospace', fontsize=9)
    fig.suptitle('Pure pursuit vs feedback linearization (simulator)', fontsize=13)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--runs', type=int, default=10, help='seeds per scenario')
    parser.add_argument('--scenarios', nargs='+', default=list(SCENARIOS))
    parser.add_argument('--plot', default=os.path.join(ROOT, 'docs', 'img',
                                                       'controller_comparison.png'))
    parser.add_argument('--workers', type=int, help='processes (default: one per core)')
    args = parser.parse_args()

    rows = run_all(args.scenarios, range(args.runs), args.workers)
    print_table(rows, args.scenarios)
    save_figure(rows, args.scenarios, args.plot)
    print(f'saved {args.plot}')


if __name__ == '__main__':
    main()
