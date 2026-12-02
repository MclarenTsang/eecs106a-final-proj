"""Plot simulator localization and navigation outcomes at multiple camera heights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_sim
from eye_sim.sensors import EyeParams


def measure(job):
    height, use_lidar, seed, focal_px, pixel_noise = job
    result = run_sim.run(
        'realistic', seed=seed, use_lidar=use_lidar, record=True,
        overrides={'eye': {'height': height, 'focal_px': focal_px, 'pixel_noise': pixel_noise}},
    )
    recording = result['recording']
    stamps = recording.array('fix', 'stamp')
    t = recording.array('truth', 't')
    truth = recording.array('truth', 'pose')
    xy = np.column_stack([np.interp(stamps, t, truth[:, axis]) for axis in range(2)])
    fixes = recording.array('fix', 'pose')
    raw_rms = np.sqrt(np.mean(np.sum((fixes[:, :2] - xy) ** 2, axis=1))) if len(stamps) else np.nan
    return raw_rms, result['est_rms'], result['success']


def save_figure(heights, groups, pred_distance, focal_px, pixel_noise, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (error, success) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    curve = np.linspace(min(heights), max(heights), 200)
    prediction = 100 * pixel_noise * (pred_distance ** 2 + curve ** 2) / (curve * focal_px)
    error.plot(curve, prediction, '--', color='0.35',
               label=f'Predicted range error at {pred_distance:g} m')
    for enabled, color in [(True, 'tab:blue'), (False, 'tab:orange')]:
        trials = np.array([groups[enabled, h] for h in heights])
        metrics = np.nanmean(trials, axis=1)
        label = 'LiDAR on' if enabled else 'LiDAR off'
        error.plot(heights, 100 * metrics[:, 0], 'o:', color=color, label=f'Raw fixes, {label}')
        error.plot(heights, 100 * metrics[:, 1], 's-', color=color, label=f'EKF, {label}')
        success.plot(heights, 100 * metrics[:, 2], 'o-', color=color, label=label)
    error.set_ylabel('Position error (cm)')
    error.set_title('Simulated camera-height sweep')
    success.set_ylabel('Successful runs (%)')
    success.set_xlabel('Camera height (m)')
    success.set_xticks(heights)
    success.set_ylim(-4, 104)
    for axis in (error, success):
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heights', nargs='+', type=float, default=[0.25, 0.5, 1.0, 1.5])
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--distance', type=float, default=2.0)
    parser.add_argument('--focal-px', type=float, default=EyeParams.focal_px)
    parser.add_argument('--pixel-noise', type=float, default=EyeParams.pixel_noise)
    parser.add_argument('--out', type=Path, default=Path(run_sim.ROOT) / 'docs/img/height_sweep.png')
    args = parser.parse_args()
    if (min(args.heights) <= 0 or args.distance <= 0 or args.focal_px <= 0 or
            args.pixel_noise <= 0 or args.seeds < 1 or args.workers < 1):
        parser.error('heights, distance, focal length, noise, seeds and workers must be positive')

    heights = sorted(set(args.heights))
    cases = [(lidar, height) for lidar in (True, False) for height in heights]
    jobs = [(height, lidar, seed, args.focal_px, args.pixel_noise)
            for lidar, height in cases for seed in range(args.seeds)]
    if args.workers == 1:
        rows = list(map(measure, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(measure, jobs))
    groups = {case: rows[i * args.seeds:(i + 1) * args.seeds] for i, case in enumerate(cases)}
    for (lidar, height), results in groups.items():
        raw, ekf, reached = np.asarray(results).T
        print(f'{height:.2f} m | LiDAR {"on" if lidar else "off"} | '
              f'{int(reached.sum())}/{len(reached)} reached | '
              f'raw {100 * np.nanmean(raw):.2f} cm | EKF {100 * np.nanmean(ekf):.2f} cm')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(heights, groups, args.distance, args.focal_px, args.pixel_noise, args.out)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
