"""Run the issue #14 acceptance course without changing the camera or fix rate."""
from statistics import mean

from run_sim import run


def test_active_tracker_reaches_goals_and_accepts_at_least_261_fixes_per_run_on_average():
    # Keep the original Realistic camera placement for comparison with #14.
    camera = {'height': 0.75, 'y': -0.6}
    results = [run('realistic', seed=seed, tracker=True, overrides={'eye': camera})
               for seed in range(10)]
    counts = [result['fixes_used'] for result in results]
    assert all(result['success'] for result in results)
    assert mean(counts) >= 261, counts
