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
