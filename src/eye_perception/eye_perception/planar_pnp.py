"""Pose of a square tag from its 4 image corners, in plain numpy (no OpenCV).

A drop-in for the cv2.solvePnP calls in tag_detector.tag_poses, built only from course
material, so every step can be read and tested:

  1. Lens model. Pinhole K plus the plumb_bob distortion from /camera_info. Corners are
     undistorted to normalized image coordinates x = (X/Z, Y/Z).
  2. Homography. The tag is a plane (z = 0 in the tag frame), so its corners map to the image
     by a 3x3 homography, H ~ [r1 r2 t]. Solved by DLT: a stack of linear equations, the
     null vector from the SVD.
  3. Rotation. Scale H so r1 and r2 have unit length, r3 = r1 x r2, then snap [r1 r2 r3] to
     the nearest rotation matrix (SVD, U V^T).
  4. Refinement. Gauss-Newton with damping (Levenberg-Marquardt) on the reprojection error in
     pixels, rotation updated on the left by the exponential map, R <- exp(w^) R.
  5. Planar ambiguity. A small or distant tag tilted one way projects almost the same as one
     tilted the other way. The second pose is found by mirroring the refined pose's tag normal
     about the line of sight and refining again. Both come back, best first.

Frames are tag_detector's: T_cam_tag maps tag-frame points into the OpenCV camera frame
(x right, y down, z forward); tag origin at the centre of the black square, z out of the face.
"""
import numpy as np


# ---------- rotations ----------

def hat(w):
    """3-vector -> skew-symmetric matrix, hat(a) @ b = a x b."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w):
    """Rodrigues' formula: rotation vector (axis * angle) -> rotation matrix."""
    w = np.asarray(w, dtype=float).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + hat(w)
    k = hat(w / theta)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def log_so3(R):
    """Rotation matrix -> rotation vector (the inverse of exp_so3), angle in [0, pi]."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(c))
    if theta < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.pi - theta < 1e-6:                           # near 180 degrees: axis from R + I
        B = (R + np.eye(3)) / 2.0
        axis = B[:, int(np.argmax(np.diag(B)))]
        return theta * axis / np.linalg.norm(axis)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return theta * w / (2.0 * np.sin(theta))


def nearest_rotation(M):
    """The rotation matrix closest to M (Frobenius norm): U V^T, with the sign of det fixed."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# ---------- camera model ----------

def _coeffs(dist):
    """plumb_bob (k1 k2 p1 p2 [k3]) or rational (k1 k2 p1 p2 k3 k4 k5 k6), padded to 8."""
    d = np.zeros(8)
    if dist is not None and len(dist):
        d0 = np.ravel(np.asarray(dist, dtype=float))[:8]
        d[:len(d0)] = d0
    return d


def distort(xn, dist):
    """Normalized undistorted (N, 2) -> normalized distorted (N, 2), OpenCV's model."""
    k1, k2, p1, p2, k3, k4, k5, k6 = _coeffs(dist)
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack([xd, yd])


def undistort(px, K, dist, iterations=20):
    """Pixels (N, 2) -> normalized undistorted coordinates (N, 2).

    Distortion has no closed-form inverse, so this is the fixed-point loop cv2.undistortPoints
    uses: guess x, see where distort() sends it, correct by the difference.
    """
    px = np.asarray(px, dtype=float).reshape(-1, 2)
    xd = np.column_stack([(px[:, 0] - K[0, 2] - K[0, 1] * (px[:, 1] - K[1, 2]) / K[1, 1]) / K[0, 0],
                          (px[:, 1] - K[1, 2]) / K[1, 1]])
    if not np.any(_coeffs(dist)):
        return xd
    x = xd.copy()
    for _ in range(iterations):
        x = x + (xd - distort(x, dist))
    return x


def project(P_cam, K, dist=None):
    """Camera-frame points (N, 3) -> pixels (N, 2), with lens distortion."""
    P_cam = np.asarray(P_cam, dtype=float).reshape(-1, 3)
    xn = P_cam[:, :2] / P_cam[:, 2:3]
    xd = distort(xn, dist)
    u = K[0, 0] * xd[:, 0] + K[0, 1] * xd[:, 1] + K[0, 2]
    v = K[1, 1] * xd[:, 1] + K[1, 2]
    return np.column_stack([u, v])


# ---------- the solve ----------

def homography_dlt(src, dst):
    """3x3 H with dst ~ H src, from >= 4 point pairs (N, 2), by DLT.

    Each pair gives two rows of A h = 0 (h is H flattened); h is the right singular vector of
    A with the smallest singular value. Hartley normalization keeps A well conditioned.
    """
    def normalizer(p):
        c = p.mean(axis=0)
        s = np.sqrt(2.0) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-12)
        return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])

    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    Ts, Td = normalizer(src), normalizer(dst)
    a = (Ts @ np.column_stack([src, np.ones(len(src))]).T).T
    b = (Td @ np.column_stack([dst, np.ones(len(dst))]).T).T
    rows = []
    for (x, y, w), (u, v, z) in zip(a, b):
        rows.append([0, 0, 0, -z * x, -z * y, -z * w, v * x, v * y, v * w])
        rows.append([z * x, z * y, z * w, 0, 0, 0, -u * x, -u * y, -u * w])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    H = Vt[-1].reshape(3, 3)
    return np.linalg.inv(Td) @ H @ Ts


def pose_from_homography(H):
    """(R, t) from H ~ [r1 r2 t], where H maps tag-plane (X, Y, 1) to normalized image coords."""
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    scale = np.linalg.norm(h1) + np.linalg.norm(h2)
    if not np.isfinite(scale) or scale < 1e-12:
        raise np.linalg.LinAlgError('degenerate homography')
    s = 2.0 / scale
    if s * h3[2] < 0:                                  # the tag is in front of the camera
        s = -s
    r1, r2 = s * h1, s * h2
    R = nearest_rotation(np.column_stack([r1, r2, np.cross(r1, r2)]))
    return R, s * h3


def reprojection_rms(R, t, obj, img, K, dist=None):
    """RMS pixel distance between the projected tag corners and the measured ones."""
    proj = project(obj @ R.T + t, K, dist)
    return float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))


def refine(R, t, obj, img, K, dist=None, iterations=200):
    """Levenberg-Marquardt on the pixel residuals; 6 unknowns (rotation step w, translation t).

    Each step solves (J^T J + mu D) d = -J^T r. A small mu is Gauss-Newton (fast near the
    answer); a large mu is a short downhill step (safe far from it). mu drops after a step that
    lowers the error and grows until one does. It stops when no step of any size helps.

    Jacobian by the chain rule. A corner at p = R P + t in the camera frame moves by
    dp = w x (R P) + dt for a small step (w, dt), so dp/d(w, dt) = [-hat(R P), I]. The 2x3
    d(pixel)/dp goes through the lens model, so it is taken by central differences, all corners
    in one project() call.
    """
    def residual(R_, t_):
        return (project(obj @ R_.T + t_, K, dist) - img).ravel()

    def step(R_, t_, d):
        return exp_so3(d[:3]) @ R_, t_ + d[3:]

    n = len(obj)
    r = residual(R, t)
    cost = r @ r
    mu = 1e-3
    for _ in range(iterations):
        q = obj @ R.T                                    # R P, (n, 3)
        p = q + t
        h = 1e-6 * np.linalg.norm(p, axis=1, keepdims=True)          # step ~ 1e-6 of the range
        shifts = np.concatenate([np.eye(3), -np.eye(3)])             # +x +y +z -x -y -z
        moved = project((p[:, None, :] + h[:, None, :] * shifts[None]).reshape(-1, 3), K, dist)
        moved = moved.reshape(n, 6, 2)
        dpix_dp = np.transpose(moved[:, :3] - moved[:, 3:], (0, 2, 1)) / (2 * h[:, :, None])
        dp_dx = np.concatenate([np.stack([-hat(qi) for qi in q]),
                                np.broadcast_to(np.eye(3), (n, 3, 3))], axis=2)   # (n, 3, 6)
        J = (dpix_dp @ dp_dx).reshape(2 * n, 6)
        A, g = J.T @ J, J.T @ r
        D = np.diag(np.diag(A) + 1e-12)
        improved = False
        while mu < 1e12:
            d = -np.linalg.solve(A + mu * D, g)
            R2, t2 = step(R, t, d)
            if t2[2] > 0:
                r2 = residual(R2, t2)
                if r2 @ r2 < cost:
                    gain = cost - r2 @ r2
                    R, t, r, cost = R2, t2, r2, r2 @ r2
                    mu = max(mu / 5.0, 1e-9)
                    improved = True
                    break
            mu *= 5.0
        if not improved or gain < 1e-14 * (cost + 1e-14):
            break
    return R, t


def mirror_pose(R, t):
    """The other candidate of the planar ambiguity.

    Seen from far away, moving each corner toward or away from the camera along the line of
    sight barely moves its image. So flip every corner's depth about the tag centre: reflect
    the tag's x and y axes through the plane facing the camera, M = I - 2 v v^T with v the unit
    line of sight. A reflection turns the frame left-handed; negating the new z column makes it
    a rotation again: R' = M R diag(1, 1, -1). The tag normal ends up mirrored about v, and the
    centre t does not move. For a tag facing the camera head-on this is the same pose.
    """
    v = t / np.linalg.norm(t)
    M = np.eye(3) - 2.0 * np.outer(v, v)
    return M @ R @ np.diag([1.0, 1.0, -1.0]), t.copy()


def square_points(size):
    """Tag corners in the tag frame, in ArUco order (same as tag_detector.object_points)."""
    h = size / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def solve_planar(obj, img, K, dist=None):
    """Every plausible (R, t) for coplanar points obj (N, 3) with z = 0 seen at pixels img (N, 2),
    as a list of (T_cam_obj 4x4, reprojection RMS px), best first. Empty if the solve fails."""
    obj = np.asarray(obj, dtype=float).reshape(-1, 3)
    img = np.asarray(img, dtype=float).reshape(-1, 2)
    K = np.asarray(K, dtype=float)
    if not (np.all(np.isfinite(img)) and np.all(np.isfinite(K))):
        return []

    def usable(R, t):
        return np.all(np.isfinite(R)) and np.all(np.isfinite(t)) and t[2] > 0

    out = []

    def keep(R, t):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        if not any(np.allclose(T, U, atol=1e-6) for U, _ in out):
            out.append((T, reprojection_rms(R, t, obj, img, K, dist)))

    try:
        R, t = pose_from_homography(homography_dlt(obj[:, :2], undistort(img, K, dist)))
        if not usable(R, t):
            return []
        R, t = refine(R, t, obj, img, K, dist)
        if not usable(R, t):
            return []
        keep(R, t)
        # Mirror the refined pose, not the homography one: with noisy corners the homography
        # pose can sit halfway between the two answers, and its mirror then falls back into
        # the same one.
        R2, t2 = refine(*mirror_pose(R, t), obj, img, K, dist)
        if usable(R2, t2):
            keep(R2, t2)
    except np.linalg.LinAlgError:
        pass
    out.sort(key=lambda c: c[1])
    return out


def tag_poses(corners, size, K, dist=None):
    """Same contract as tag_detector.tag_poses: [(T_cam_tag, reprojection_px), ...], best first.

    corners  (4, 2) pixels in ArUco order; size the black square's edge in metres;
    K 3x3; dist the /camera_info distortion (None or empty = none).
    """
    return solve_planar(square_points(size), corners, K, dist)
