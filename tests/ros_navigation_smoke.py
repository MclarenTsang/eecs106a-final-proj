"""Validate a real ROS Floor bag and replay its recorded sensor streams."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from bag_to_recording import convert
from replay import replay
from eye_sim.scenarios import SCENARIOS


def main(bag):
    rec = convert(bag)
    required = ('odom', 'scan', 'fix', 'grid', 'cmd', 'goal', 'truth', 'state', 'lidar_map')
    counts = {name: rec.count(name) for name in required}
    print('Recorded:', counts, flush=True)
    assert all(counts.values()), f'missing streams: {counts}'
    for name in ('odom', 'scan', 'fix', 'state', 'lidar_map'):
        t, stamp = rec.array(name, 't'), rec.array(name, 'stamp')
        age = t - stamp
        print(f'{name}: duration={t[-1]-t[0]:.2f}s age min/median/p95/last='
              f'{np.min(age):.3f}/{np.median(age):.3f}/{np.percentile(age,95):.3f}/{age[-1]:.3f}s '
              f'nonmonotonic stamps={np.count_nonzero(np.diff(stamp) <= 0)}', flush=True)
    goal = np.asarray(SCENARIOS['floor']['goal'])
    assert counts['goal'] == 1 and np.allclose(rec.array('goal', 'xy')[0], goal), 'original goal missing'
    truth = rec.array('truth', 'pose')[:, :2]
    print(f'Ground truth first={truth[0]} last={truth[-1]} goal={goal}', flush=True)
    distance = float(np.linalg.norm(truth[-1] - goal))
    times = rec.array('truth', 't')
    settled = truth[times >= times[-1] - 5.0]
    drift = float(np.linalg.norm(settled - settled[-1], axis=1).max())
    print(f'Final ground-truth distance: {distance:.3f} m; last 5 s drift: {drift:.3f} m', flush=True)
    cmd_t = rec.array('cmd', 't')
    commands = rec.array('cmd', 'cmd')[cmd_t >= cmd_t[-1] - 5.0]
    max_cmd = np.max(np.abs(commands), axis=0)
    print(f'Last 5 s max command: v={max_cmd[0]:.4f}, w={max_cmd[1]:.4f}', flush=True)
    result = replay(rec)
    maps = result['live_maps']
    print(f"Replay: {result['live_state_count']} matched states, "
          f"state RMS={result['live_state_rms']}, maps={maps}", flush=True)
    assert distance < 0.10, 'simulator did not settle at the original goal'
    assert len(settled) >= 10 and drift < 0.02, 'simulator did not remain stopped'
    assert len(commands) >= 10 and np.all(max_cmd < 1e-6), 'controller did not sustain zero command'
    assert rec.array('odom', 't')[-1] - rec.array('state', 't')[-1] < 2.0, 'state stopped before the run ended'
    assert rec.array('scan', 't')[-1] - rec.array('lidar_map', 't')[-1] < 2.0, 'map stopped before the run ended'
    assert result['live_state_count'] > 0 and math.isfinite(result['live_state_rms'])
    assert maps['matched'] > 0 and maps['cells'] > 0
    assert np.allclose(result['scene']['goal'], goal)


if __name__ == '__main__':
    main(sys.argv[1])
