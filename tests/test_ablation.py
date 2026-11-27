"""C5: the estimate ablation. The Stack's three ekf_inputs modes and the tool that compares them."""
import numpy as np
import pytest

import ablation
import run_sim
from stack import Stack

COV = np.diag([1e-4, 1e-4, 1e-4])


def drive(mode, fixes=()):
    """A first fix at (1, 1), 10 cm of odometry along x, then `fixes`; returns the stack."""
    stack = Stack(None, ekf_inputs=mode)
    stack.on_odom((5.0, 5.0, 0.0), 0.0)
    assert stack.on_fix((1.0, 1.0, 0.0), COV, 0.0)
    stack.on_odom((5.1, 5.0, 0.0), 0.1)
    for pose in fixes:
        stack.on_fix(pose, COV, 0.1)
    return stack


def test_full_fuses_odometry_and_later_fixes():
    stack = drive('full', fixes=[(1.12, 1.0, 0.0)])
    assert 1.1 < stack.ekf.x[0] < 1.12 and stack.accepted == 1


def test_odom_takes_the_first_fix_and_ignores_the_later_ones():
    stack = drive('odom', fixes=[(1.12, 1.0, 0.0), (1.12, 1.0, 0.0)])
    assert np.allclose(stack.ekf.x, (1.1, 1.0, 0.0))       # first fix + odometry, nothing else
    assert stack.accepted == stack.rejected == 0
    assert not stack.on_fix((1.12, 1.0, 0.0), COV, 0.2)


def test_camera_does_not_use_odometry_and_each_fix_sets_the_state():
    stack = drive('camera')
    assert np.allclose(stack.ekf.x, (1.0, 1.0, 0.0))       # 10 cm of odometry changed nothing
    stack.on_fix((2.0, 1.5, 0.3), COV, 0.2)                # no gate: 1 m away is just the new pose
    assert np.allclose(stack.ekf.x, (2.0, 1.5, 0.3)) and stack.accepted == 1
    stack.on_odom((5.2, 5.0, 0.0), 0.2)
    assert np.allclose(stack.ekf.x, (2.0, 1.5, 0.3))


@pytest.mark.parametrize('mode, scan_matching', [('full', True), ('odom', False),
                                                 ('camera', False)])
def test_only_the_full_estimate_uses_scan_matching(mode, scan_matching):
    assert Stack(None, ekf_inputs=mode).scan_matching is scan_matching


def test_run_with_an_ablated_estimate_drives_on_it():
    full = run_sim.run('floor', seed=0)
    odom = run_sim.run('floor', seed=0, ekf_inputs='odom')
    assert full['success'] and full['fixes_used'] > 100
    assert odom['fixes_used'] == 0 and odom['est_rms'] > 5 * full['est_rms']


def test_ablation_table_and_figure(tmp_path, capsys):
    pytest.importorskip('matplotlib')
    rows = ablation.run_all(('floor',), range(2))
    ablation.print_table(rows, ('floor',))
    out = capsys.readouterr().out
    assert all(label.replace('\n', ' ') in out for label, _ in ablation.CASES.values())
    assert 'floor      full                2/2' in out
    figure = tmp_path / 'ablation.png'
    ablation.save_figure(rows, ('floor',), figure)
    assert figure.stat().st_size > 20_000
