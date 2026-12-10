"""ArUco detection and per-tag pose: image in, {id: T_cam_tag} out.

numpy + OpenCV, no ROS. Adapted from the ros2_aruco node used in Lab 4/7
(Nathan Sprague, ros2_aruco), rewritten around cv2.solvePnP with IPPE_SQUARE.

Works with both OpenCV APIs:
  - 4.7 and newer (pip opencv-python): cv2.aruco.ArucoDetector
  - 4.5/4.6 (the python3-opencv that ships with ROS 2 Humble): cv2.aruco.detectMarkers

Frames follow tag_localizer: T_cam_tag maps tag-frame points into the OpenCV
camera frame (x right, y down, z forward). Tag frame: x to the right and y up
when you read the tag, z out of the face toward the viewer, origin at the
centre of the black square.
"""
import cv2
import numpy as np

from eye_perception import planar_pnp

# Subpixel corner refinement: worth ~2x in pose accuracy on small tags.
_REFINE = getattr(cv2.aruco, 'CORNER_REFINE_SUBPIX', 1)


def get_dictionary(name):
    """'DICT_5X5_250' -> the OpenCV dictionary. Raises ValueError on an unknown name."""
    code = getattr(cv2.aruco, name, None)
    if not name.startswith('DICT_') or not isinstance(code, int):
        options = ', '.join(n for n in dir(cv2.aruco) if n.startswith('DICT_'))
        raise ValueError(f'unknown ArUco dictionary {name!r}; options: {options}')
    return cv2.aruco.getPredefinedDictionary(code)


def _parameters():
    if hasattr(cv2.aruco, 'DetectorParameters_create'):          # OpenCV < 4.7
        params = cv2.aruco.DetectorParameters_create()
    else:
        params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = _REFINE
    return params


class Detector:
    """Finds tags of one dictionary. Build once, call detect() per frame."""

    def __init__(self, dictionary='DICT_5X5_250'):
        self.dictionary = get_dictionary(dictionary) if isinstance(dictionary, str) else dictionary
        self.params = _parameters()
        if hasattr(cv2.aruco, 'ArucoDetector'):                   # OpenCV >= 4.7
            self._detector = cv2.aruco.ArucoDetector(self.dictionary, self.params)
        else:
            self._detector = None

    def detect(self, image):
        """{id: corners} for every tag seen. corners is (4, 2) float pixels, in ArUco order:
        top-left, top-right, bottom-right, bottom-left as the tag is read.

        If the same id appears twice, the bigger one wins.
        """
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        found = {}
        if ids is None:
            return found
        for c, i in zip(corners, ids.ravel()):
            c = np.asarray(c, dtype=float).reshape(4, 2)
            i = int(i)
            if i not in found or area_px(c) > area_px(found[i]):
                found[i] = c
        return found


def detect(image, dictionary='DICT_5X5_250'):
    """One-shot detect(). In a loop, build a Detector once instead."""
    return Detector(dictionary).detect(image)


def area_px(corners):
    """Area of the tag in the image (pixels^2), by the shoelace formula."""
    x, y = corners[:, 0], corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def object_points(size):
    """Tag corners in the tag frame, in the order ArUco reports them (what IPPE_SQUARE wants)."""
    h = size / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def tag_poses(corners, size, K, dist=None, solver='numpy'):
    """Every plausible T_cam_tag for one tag, best first, as a list of (T, reprojection_error_px).

    solver='numpy' (the default) uses planar_pnp: the same contract, built from the homography
    and Levenberg-Marquardt with no OpenCV, and the same answers on every OpenCV version.
    solver='opencv' uses cv2.solvePnP as described below.

    A square tag has two poses that project to almost the same corners (the planar PnP
    ambiguity). Both IPPE solutions come back, plus SOLVEPNP_ITERATIVE as a backstop,
    because neither OpenCV version is trustworthy alone:
      - 4.5.4 (Humble) returns two wrong IPPE solutions for a face-on tag near the image centre;
      - 5.x sometimes returns NaN from IPPE.
    Non-finite solves and solves behind the camera are dropped; the reprojection error is
    recomputed here so every candidate is ranked the same way.

    corners  (4, 2) pixels from detect()
    size     edge length of the black square in metres
    K        3x3 camera matrix; dist the distortion from /camera_info (None or empty = none)
    """
    if solver == 'numpy':
        return planar_pnp.tag_poses(corners, size, K, dist)
    if solver != 'opencv':
        raise ValueError(f"solver must be 'opencv' or 'numpy', not {solver!r}")
    obj = object_points(size)
    img = np.asarray(corners, dtype=float).reshape(4, 1, 2)
    K = np.asarray(K, dtype=float)
    dist = np.zeros(5) if dist is None or len(dist) == 0 else np.asarray(dist, dtype=float)

    solves = []
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        solves += list(zip(rvecs, tvecs))
    except cv2.error:
        pass
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            solves.append((rvec, tvec))
    except cv2.error:
        pass

    out = []
    for rvec, tvec in solves:
        rvec, tvec = np.asarray(rvec, dtype=float).reshape(3, 1), np.asarray(tvec, dtype=float).reshape(3, 1)
        if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))) or tvec[2, 0] <= 0.0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img.reshape(4, 2)) ** 2, axis=1))))
        T = np.eye(4)
        T[:3, :3], _ = cv2.Rodrigues(rvec)
        T[:3, 3] = tvec.ravel()
        if not any(np.allclose(T, U, atol=1e-6) for U, _ in out):   # ITERATIVE often repeats IPPE
            out.append((T, err))
    out.sort(key=lambda c: c[1])
    return out


def tag_pose(corners, size, K, dist=None, solver='numpy'):
    """The best T_cam_tag (4x4) for one tag, or None if every solve failed."""
    poses = tag_poses(corners, size, K, dist, solver)
    return poses[0][0] if poses else None
