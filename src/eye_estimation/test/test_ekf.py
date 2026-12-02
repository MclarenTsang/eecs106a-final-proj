import math

import numpy as np
import pytest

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


# Recovering when lost. Same robot, camera fixes at 15 Hz that reach the filter 0.15 s after
# they were captured. `shift` is how far from the truth the camera puts the robot.

FIX_DT, VIDEO_DELAY, R_FIX = 2 * DT, 0.15, np.eye(3) * 1e-4


def feed(ekf, t0, t1, shift=(0.0, 0.0), fixes=True, delay=VIDEO_DELAY, seed=0):
    """Odometry from t0 to t1, and the fixes that arrive in that time. Returns [(t, accepted)]."""
    rng = np.random.default_rng(seed + round(t0 / DT))
    out = []
    for k in range(round(t0 / DT) + 1, round(t1 / DT) + 1):
        t = k * DT
        ekf.predict([SPEED * DT, 0.0, 0.0], t)
        if fixes and k % 2 == 0:
            seen = [SPEED * (t - delay) + shift[0], shift[1], 0.0] + rng.normal(0, 0.003, 3)
            out.append((t, ekf.update(seen, R_FIX, t - delay)))
    return out


def tracking(**kw):
    """A filter that has followed the robot for 2 s with good fixes. Truth is x = SPEED * t."""
    ekf = PoseEKF(**kw)
    ekf.reset([0.0, 0.0, 0.0], R_FIX)
    feed(ekf, 0.0, 0.5, fixes=False)                   # fills the history before fixes come in
    assert all(ok for _, ok in feed(ekf, 0.5, 2.0))
    return ekf


def test_it_resets_when_the_robot_is_put_down_a_metre_away():
    ekf = tracking()
    gated = feed(ekf, 2.0, 2.0 + 1.0, shift=(0.0, 1.0))
    assert not any(ok for _, ok in gated[:-1]) and ekf.resets == 0     # thrown out at first
    feed(ekf, 3.0, 3.2, shift=(0.0, 1.0))                              # reset_after + 0.2 s
    assert ekf.resets == 1
    assert np.linalg.norm(ekf.x[:2] - [SPEED * 3.2, 1.0]) < 0.05
    out = feed(ekf, 3.2, 5.0, shift=(0.0, 1.0))
    assert all(ok for _, ok in out) and ekf.resets == 1                # found again, stays found
    assert np.linalg.norm(ekf.x[:2] - [SPEED * 5.0, 1.0]) < 0.01


def test_a_blackout_between_two_outliers_is_not_a_second_of_gated_fixes():
    ekf = tracking()
    one = (0.0, 1.0)
    feed(ekf, 2.0, 2.0 + FIX_DT, shift=one)            # a single outlier
    feed(ekf, 2.0 + FIX_DT, 4.0, fixes=False)          # 2 s with only odometry
    feed(ekf, 4.0, 4.0 + FIX_DT, shift=one)            # and another
    assert ekf.resets == 0
    # A dense 0.4 s of outliers either side of a 0.7 s blackout spans more than a second too.
    feed(ekf, 4.0 + FIX_DT, 4.4, shift=one)
    feed(ekf, 4.4, 5.1, fixes=False)
    feed(ekf, 5.1, 5.5, shift=one)
    assert ekf.resets == 0
    assert all(ok for _, ok in feed(ekf, 5.5, 6.5))    # the next good fixes are taken


@pytest.mark.parametrize('delay', [VIDEO_DELAY, 0.0])      # fix replayed from history, or current
def test_a_short_burst_of_outliers_is_forgotten(delay):
    ekf = tracking()
    one = (0.0, 1.0)
    burst = feed(ekf, 2.0, 2.3, shift=one, delay=delay)
    assert burst and not any(ok for _, ok in burst)
    assert ekf.gated_first is not None
    assert all(ok for _, ok in feed(ekf, 2.3, 2.6, delay=delay))
    assert ekf.gated_first is None and ekf.resets == 0
    # 0.8 s more of them: 1.1 s since the first outlier, but only 0.8 s since the last good fix.
    feed(ekf, 2.6, 3.4, shift=one, delay=delay)
    assert ekf.resets == 0
    assert all(ok for _, ok in feed(ekf, 3.4, 4.0, delay=delay))


def test_a_reset_empties_the_history_and_drops_fixes_from_before_it():
    ekf = tracking()
    t = 2.0
    while not ekf.resets:
        feed(ekf, t, t + FIX_DT, shift=(0.0, 1.0))
        t += FIX_DT
    assert ekf.past == [] and ekf.gated_first is None
    x, P = ekf.x.copy(), ekf.P.copy()
    assert not ekf.update([SPEED * 2.0, 0.0, 0.0], R_FIX, stamp=ekf.since - 0.1, gate=None)
    assert ekf.late == 1 and ekf.resets == 1
    assert np.array_equal(ekf.x, x) and np.array_equal(P, ekf.P)
    assert ekf.update(x, R_FIX, stamp=ekf.since + 0.01)                # newer than the reset: taken


def test_late_fixes_do_not_count_toward_a_reset():
    ekf = tracking()
    stale = [SPEED * 1.0, 1.0, 0.0]
    for k in range(40):                                 # 40 outliers, all older than the history
        assert not ekf.update(stale, R_FIX, stamp=0.5 + 0.01 * k)
    assert ekf.late == 40 and ekf.resets == 0 and ekf.gated_first is None


def test_without_a_stamp_there_is_no_reset():
    ekf = PoseEKF()
    ekf.reset([0.0, 0.0, 0.0], R_FIX)
    for _ in range(500):
        assert not ekf.update([1.0, 1.0, 0.0], R_FIX)
    assert ekf.resets == 0



def test_out_of_order_corrections_match_chronological_fusion():
    solutions = []
    for order in ((1.0, 2.0, 3.0), (3.0, 1.0, 2.0)):
        ekf = PoseEKF(k_d=0, k_th=0, history=3.0)
        ekf.reset([0, 0, 0], np.eye(3))
        for t in (1.0, 2.0, 3.0):
            ekf.predict([1, 0, 0], t)
        for t in order:
            assert ekf.update([t + 0.5, 0, 0], np.eye(3), t, allow_reset=False)
        solutions.append((ekf.x, ekf.P))
    assert np.allclose(solutions[0][0], solutions[1][0])
    assert np.allclose(solutions[0][1], solutions[1][1])


def test_scan_outliers_cannot_reset_the_filter():
    ekf = PoseEKF(reset_after=0.5)
    ekf.reset([0, 0, 0], np.eye(3) * 0.01)
    for t in (1.0, 1.2, 1.4, 1.6):
        assert not ekf.update([5, 5, 0], np.eye(3) * 0.01, t, allow_reset=False)
    assert ekf.resets == 0
