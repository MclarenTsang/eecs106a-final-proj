"""E3: the comparison tool's numbers come from real runs and summarise correctly."""
import math

import compare_controllers


def test_one_run_per_controller_and_summary():
    rows = [compare_controllers.one(('floor', c, 0)) for c in compare_controllers.CONTROLLERS]
    assert all(r['success'] for r in rows)
    for c in compare_controllers.CONTROLLERS:
        m = compare_controllers.summarise(rows, 'floor', c)
        assert (m['n'], m['ok']) == (1, 1)
        assert 0.0 < m['track_rms'][0] < 0.05 and m['track_rms'][1] == 0.0
        assert m['alpha_rms'][0] > 0.0


def test_failed_runs_are_counted_but_not_averaged():
    rows = [dict(scenario='s', controller='pure_pursuit', seed=0, success=False, time=99.0,
                 track_rms=1.0, track_max=1.0, alpha_rms=1.0, accel_rms=1.0, min_clearance=0.0)]
    m = compare_controllers.summarise(rows, 's', 'pure_pursuit')
    assert (m['n'], m['ok']) == (1, 0) and math.isnan(m['time'][0])
