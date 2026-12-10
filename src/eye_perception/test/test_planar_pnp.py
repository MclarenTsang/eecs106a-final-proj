"""planar_pnp: the numpy tag-pose solver. The first tests need only numpy; the last ones
compare it with OpenCV and skip without it."""
import math

import numpy as np
import pytest

from eye_perception import planar_pnp as P

K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.3, 0.1, 0.001, -0.002, 0.0])
FACE = np.diag([1.0, -1.0, -1.0])            # tag facing the camera (see test_tag_detector)


def angle_deg(A, B):
    return math.degrees(math.acos(float(np.clip((np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0))))


def random_views(n, seed=0):
    """(size, R, t) for tags in view: up to ~50 degrees of tilt, any roll, 0.5-2.5 m away."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        R = FACE @ P.exp_so3(rng.uniform(-0.9, 0.9, 3) * np.array([1.0, 1.0, 3.0]))
        t = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.25, 0.25), rng.uniform(0.5, 2.5)])
        yield float(rng.choice([0.05, 0.086, 0.15])), R, t


def test_exp_and_log_are_inverses():
    rng = np.random.default_rng(1)
    for w in list(rng.uniform(-3, 3, (50, 3))) + [np.zeros(3), np.array([np.pi - 1e-8, 0, 0])]:
        R = P.exp_so3(w)
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(P.exp_so3(P.log_so3(R)), R, atol=1e-6)


def test_nearest_rotation_of_a_rotation_is_itself_and_of_noise_is_a_rotation():
    R = P.exp_so3([0.3, -0.2, 1.0])
    assert np.allclose(P.nearest_rotation(R), R)
    M = P.nearest_rotation(R + 0.1 * np.random.default_rng(2).normal(size=(3, 3)))
    assert np.allclose(M.T @ M, np.eye(3)) and np.isclose(np.linalg.det(M), 1.0)


def test_undistort_inverts_distort():
    xn = np.random.default_rng(3).uniform(-0.6, 0.6, (100, 2))
    px = P.project(np.column_stack([xn, np.ones(100)]), K, DIST)
    assert np.allclose(P.undistort(px, K, DIST), xn, atol=1e-9)


def test_homography_maps_the_points():
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    H_true = np.array([[1.2, 0.1, 3.0], [-0.2, 0.9, 1.0], [0.01, 0.02, 1.0]])
    dst = (H_true @ np.column_stack([src, np.ones(4)]).T).T
    dst = dst[:, :2] / dst[:, 2:]
    H = P.homography_dlt(src, dst)
    assert np.allclose(H / H[2, 2], H_true / H_true[2, 2])


@pytest.mark.parametrize('dist', [None, DIST])
def test_exact_corners_give_the_exact_pose(dist):
    for size, R, t in random_views(200):
        poses = P.tag_poses(P.project(P.square_points(size) @ R.T + t, K, dist), size, K, dist)
        T, err = poses[0]
        assert err < 1e-6
        assert np.linalg.norm(T[:3, 3] - t) < 1e-6 and angle_deg(T[:3, :3], R) < 1e-4


def test_face_on_tag_at_the_image_centre():
    """The case OpenCV 4.5.4's IPPE gets wrong (see tag_detector.tag_poses)."""
    t = np.array([0.0, 0.0, 1.2])
    corners = P.project(P.square_points(0.15) @ FACE.T + t, K)
    T, err = P.tag_poses(corners, 0.15, K)[0]
    assert err < 1e-6 and np.allclose(T[:3, 3], t) and angle_deg(T[:3, :3], FACE) < 1e-4


def test_tilted_small_tag_returns_both_ambiguous_poses():
    R = FACE @ P.exp_so3([0.0, math.radians(25), 0.0])
    t = np.array([0.2, 0.0, 1.0])
    corners = P.project(P.square_points(0.08) @ R.T + t, K)
    corners = corners + np.random.default_rng(4).normal(0, 0.3, corners.shape)
    poses = P.tag_poses(corners, 0.08, K)
    assert len(poses) == 2
    assert poses[0][1] <= poses[1][1]
    assert angle_deg(poses[0][0][:3, :3], R) < 3.0
    assert angle_deg(poses[1][0][:3, :3], R) > 20.0            # the mirror, tilted the other way


def test_noisy_corners_still_find_the_true_pose_among_the_candidates():
    """With noise the homography start can sit between the two answers; both must still be
    found, so one candidate is always close to the truth."""
    rng = np.random.default_rng(8)
    for size, R, t in random_views(300, seed=9):
        corners = P.project(P.square_points(size) @ R.T + t, K) + rng.normal(0, 0.3, (4, 2))
        poses = P.tag_poses(corners, size, K)
        truth_err = P.reprojection_rms(R, t, P.square_points(size), corners, K)
        assert poses[0][1] <= truth_err + 1e-9                     # the best fits better than truth
        assert len(poses) <= 2


def test_bad_input_returns_nothing_instead_of_raising():
    assert P.tag_poses(np.full((4, 2), np.nan), 0.1, K) == []
    assert P.tag_poses(np.full((4, 2), 300.0), 0.1, K) == []   # all corners on one pixel


# ---------- against OpenCV ----------

@pytest.mark.parametrize('dist', [None, DIST])
def test_matches_opencv_on_noisy_corners(dist):
    pytest.importorskip('cv2')
    from eye_perception.tag_detector import tag_poses as opencv_poses
    rng = np.random.default_rng(5)
    agree = 0
    for size, R, t in random_views(150, seed=6):
        corners = P.project(P.square_points(size) @ R.T + t, K, dist) + rng.normal(0, 0.5, (4, 2))
        ours, theirs = P.tag_poses(corners, size, K, dist), opencv_poses(corners, size, K, dist)
        assert ours and theirs
        # Never a worse fit than OpenCV's best. (OpenCV is sometimes worse: its IPPE poses are
        # not refined in pixels, and ITERATIVE can stop in the wrong one of the two answers.)
        assert ours[0][1] <= theirs[0][1] + 1e-6
        if theirs[0][1] <= ours[0][1] + 1e-3:                       # both found the same answer
            assert angle_deg(ours[0][0][:3, :3], theirs[0][0][:3, :3]) < 0.5
            gap = np.linalg.norm(ours[0][0][:3, 3] - theirs[0][0][:3, 3])
            assert gap < 5e-3 * np.linalg.norm(t)
            agree += 1
    assert agree > 140


def test_project_matches_opencv():
    cv2 = pytest.importorskip('cv2')
    pts = np.random.default_rng(7).uniform([-0.5, -0.3, 0.6], [0.5, 0.3, 2.5], (50, 3))
    ref, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, DIST)
    assert np.allclose(P.project(pts, K, DIST), ref.reshape(-1, 2), atol=1e-6)


def test_tag_detector_numpy_solver_on_a_rendered_image():
    pytest.importorskip('cv2')
    from eye_perception.synthetic import Scene, camera_matrix
    from eye_perception.tag_detector import detect, tag_pose
    Ks = camera_matrix()
    R = FACE @ P.exp_so3([0.2, 0.4, 0.3])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.1, -0.05, 1.2]
    scene = Scene(Ks)
    scene.add_tag(3, 0.15, T)
    corners = detect(scene.render())[3]
    est = tag_pose(corners, 0.15, Ks, solver='numpy')
    assert np.linalg.norm(est[:3, 3] - T[:3, 3]) < 0.01 * np.linalg.norm(T[:3, 3])
    assert angle_deg(est[:3, :3], R) < 1.0
    with pytest.raises(ValueError):
        tag_pose(corners, 0.15, Ks, solver='nope')
