import math

import numpy as np

from eye_estimation.ekf import PoseEKF, odom_delta


def test_odom_delta_is_in_the_body_frame():
    prev = np.array([1.0, 2.0, math.pi / 2])
    cur = np.array([1.0, 2.5, math.pi / 2 + 0.1])      # moved 0.5 m "forward" (world +y)
    assert np.allclose(odom_delta(prev, cur), [0.5, 0.0, 0.1])


def test_predict_does_not_depend_on_where_odom_started():
    ekf = PoseEKF()
    ekf.reset([1.0, 1.0, math.pi / 2], np.eye(3) * 1e-4)
    ekf.predict(odom_delta(np.array([5.0, 5.0, 0.0]), np.array([5.2, 5.0, 0.0])))
    assert np.allclose(ekf.x, [1.0, 1.2, math.pi / 2])


def test_uncertainty_grows_with_motion_and_shrinks_with_a_fix():
    ekf = PoseEKF()
    ekf.reset([0.0, 0.0, 0.0], np.eye(3) * 1e-4)
    before = np.trace(ekf.P)
    for _ in range(50):
        ekf.predict([0.02, 0.0, 0.01])
    grown = np.trace(ekf.P)
    assert grown > before
    assert ekf.update(ekf.x + [0.01, -0.01, 0.0], np.eye(3) * 1e-4)
    assert np.trace(ekf.P) < grown


def test_update_moves_toward_the_fix_and_wraps_heading():
    ekf = PoseEKF()
    ekf.reset([0.0, 0.0, math.pi - 0.05], np.eye(3) * 0.01)
    assert ekf.update([0.1, 0.0, -math.pi + 0.05], np.eye(3) * 0.01, gate=None)
    assert math.isclose(ekf.x[0], 0.05, abs_tol=1e-9)
    assert abs(abs(ekf.x[2]) - math.pi) < 1e-6          # met halfway across the +/- pi seam


def test_outlier_is_gated_out():
    ekf = PoseEKF()
    ekf.reset([0.0, 0.0, 0.0], np.eye(3) * 1e-4)
    before = ekf.x.copy()
    assert not ekf.update([1.0, 1.0, 0.0], np.eye(3) * 1e-4)
    assert np.array_equal(ekf.x, before)


# Delay compensation. The robot drives along x at 0.2 m/s, odometry at 30 Hz.

SPEED, DT = 0.2, 1 / 30


def drive(seconds, history=1.0):
    """A filter that has tracked the robot perfectly for `seconds`. Truth is x = SPEED * t."""
    ekf = PoseEKF(history=history)
    ekf.reset([0.0, 0.0, 0.0], np.eye(3) * 1e-2)
    for k in range(1, round(seconds / DT) + 1):
        ekf.predict([SPEED * DT, 0.0, 0.0], k * DT)
    return ekf


def snapshot(ekf):
    return ekf.x.copy(), ekf.P.copy(), [(t, x.copy(), P.copy(), list(d)) for t, x, P, d in ekf.past]


def test_a_late_fix_is_applied_at_its_own_time():
    R = np.eye(3) * 1e-4
    fix = [SPEED * 0.7, 0.0, 0.0]                      # the true pose 0.3 s before "now" (t = 1.0)
    truth = np.array([SPEED * 1.0, 0.0])
    compensated, plain = drive(1.0), drive(1.0)
    assert compensated.update(fix, R, stamp=0.7)
    assert plain.update(fix, R)                        # no stamp: applied as if it were current
    err_compensated = np.linalg.norm(compensated.x[:2] - truth)
    err_plain = np.linalg.norm(plain.x[:2] - truth)
    assert err_compensated < 1e-3 < 1e-2 < err_plain


def test_a_late_fix_corrects_the_states_it_replays_through():
    ekf = drive(1.0)
    ekf.x = ekf.x + [0.0, 0.05, 0.0]                   # the estimate has drifted sideways...
    ekf.past = [(t, x + [0.0, 0.05, 0.0], P, d) for t, x, P, d in ekf.past]   # ...all along
    before = np.trace(ekf.P)
    assert ekf.update([SPEED * 0.7, 0.0, 0.0], np.eye(3) * 1e-4, stamp=0.7)
    assert abs(ekf.x[1]) < 0.01                        # pulled back across the replayed steps
    assert np.trace(ekf.P) < before
    assert all(abs(x[1]) < 0.01 for t, x, _, _ in ekf.past if t > 0.7 + DT)   # history re-stored


def test_a_gated_late_fix_changes_nothing():
    ekf = drive(1.0)
    x, P, past = snapshot(ekf)
    assert not ekf.update([1.0, 1.0, 0.0], np.eye(3) * 1e-4, stamp=0.7)
    assert ekf.late == 0
    x1, P1, past1 = snapshot(ekf)
    assert np.array_equal(x, x1) and np.array_equal(P, P1)
    assert len(past) == len(past1)
    for (t0, x0, P0, d0), (t1, x1, P1, d1) in zip(past, past1):
        assert t0 == t1 and d0 == d1
        assert np.array_equal(x0, x1) and np.array_equal(P0, P1)


def test_a_fix_older_than_the_history_is_dropped_and_counted():
    ekf = drive(2.0)
    x, P, past = snapshot(ekf)
    assert not ekf.update([SPEED * 0.5, 0.0, 0.0], np.eye(3) * 1e-4, stamp=0.5)
    assert ekf.late == 1
    assert not ekf.update([SPEED * 0.9, 0.0, 0.0], np.eye(3) * 1e-4, stamp=0.9)
    assert ekf.late == 2
    assert np.array_equal(x, ekf.x) and np.array_equal(P, ekf.P)
    assert len(ekf.past) == len(past)
    assert ekf.update([SPEED * 1.5, 0.0, 0.0], np.eye(3) * 1e-4, stamp=1.5)     # inside 1 s
    assert ekf.late == 2


def test_history_keeps_only_the_last_second():
    ekf = drive(3.0)
    assert 30 <= len(ekf.past) <= 31
    assert ekf.past[-1][0] - ekf.past[0][0] <= 1.0 + 1e-9


def test_without_a_stamp_it_behaves_as_before():
    # x and P from the filter before delay compensation, same inputs.
    expected_x = [0.508538556276, 0.094809368319, 0.210752927512]
    expected_P_diag = [9.134117505141e-04, 9.169696373138e-04, 9.037694381962e-04]
    for stamped in (False, True):
        ekf = PoseEKF()
        ekf.reset([0.0, 0.0, 0.0], np.eye(3) * 1e-2)
        for k in range(30):
            ekf.predict([0.02, 0.0, 0.01], k * DT if stamped else None)
        # No stamp, or one at the newest prediction, means "current".
        assert ekf.update([0.5, 0.1, 0.2], np.eye(3) * 1e-3, stamp=29 * DT if stamped else None)
        assert np.allclose(ekf.x, expected_x, atol=1e-9, rtol=0)
        assert np.allclose(np.diag(ekf.P), expected_P_diag, atol=1e-12, rtol=0)
        assert ekf.late == 0
