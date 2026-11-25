"""Synthetic camera images of ArUco tags at known poses, for tests and for trying things offline.

numpy + OpenCV, no ROS. No lens distortion, no noise, no blur: the point is a
known ground truth, not realism.
"""
import cv2
import numpy as np

from eye_perception.tag_detector import get_dictionary
from eye_perception.tag_localizer import inv_T

SUPERSAMPLE = 4          # render this much finer, then shrink: anti-aliased tag edges
QUIET_ZONE = 0.25        # white margin around the black square, as a fraction of its size


def marker_image(dictionary, tag_id, px):
    """The tag's black square as a px x px uint8 image (both OpenCV APIs)."""
    d = get_dictionary(dictionary) if isinstance(dictionary, str) else dictionary
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(d, tag_id, px)
    return cv2.aruco.drawMarker(d, tag_id, px)


def project(K, T_cam_x, points):
    """Pinhole projection of (N, 3) points in frame x to (N, 2) pixels (pixel centres at integers)."""
    p = (T_cam_x[:3, :3] @ np.asarray(points, dtype=float).T).T + T_cam_x[:3, 3]
    uv = (np.asarray(K, dtype=float) @ p.T).T
    return uv[:, :2] / uv[:, 2:3]


class Scene:
    """A grey image you paint tags into. render() returns the finished BGR image."""

    def __init__(self, K, width=1280, height=720, background=110, dictionary='DICT_5X5_250'):
        s = SUPERSAMPLE
        self.K = np.asarray(K, dtype=float)
        # Scale K so pixel centres stay at integers: u' = s (u + 0.5) - 0.5.
        self.Ks = self.K.copy()
        self.Ks[:2] *= s
        self.Ks[0, 2] += 0.5 * (s - 1)
        self.Ks[1, 2] += 0.5 * (s - 1)
        self.size = (width, height)
        self.big = np.full((height * s, width * s), background, np.uint8)
        self.dictionary = get_dictionary(dictionary)

    def add_tag(self, tag_id, size, T_cam_tag, marker_px=200):
        """Paint tag `tag_id` (black square `size` m) at T_cam_tag, with a white quiet zone."""
        q = int(round(QUIET_ZONE * marker_px))
        src = np.full((marker_px + 2 * q, marker_px + 2 * q), 255, np.uint8)
        src[q:q + marker_px, q:q + marker_px] = marker_image(self.dictionary, tag_id, marker_px)
        half = size / 2.0 * src.shape[0] / marker_px            # half-width including the margin
        self.add_plane(src, half, half, T_cam_tag)

    def add_plane(self, src, half_w, half_h, T_cam_plane):
        """Paint a flat grey image `src` spanning [-half_w, half_w] x [-half_h, half_h] m of a
        plane at T_cam_plane. Plane frame like a tag's: x right, y up, so src's top-left
        corner is at (-half_w, +half_h)."""
        corners = np.array([[-half_w, half_h, 0.0], [half_w, half_h, 0.0],
                            [half_w, -half_h, 0.0], [-half_w, -half_h, 0.0]])
        if np.any((T_cam_plane[:3, :3] @ corners.T).T[:, 2] + T_cam_plane[2, 3] <= 0.05):
            raise ValueError('plane is behind (or too close to) the camera')
        dst = project(self.Ks, T_cam_plane, corners).astype(np.float32)
        h_src, w_src = src.shape[:2]
        # Outer edges of the source image, not its pixel centres.
        src_pts = np.array([[-0.5, -0.5], [w_src - 0.5, -0.5], [w_src - 0.5, h_src - 0.5],
                            [-0.5, h_src - 0.5]], np.float32)
        H = cv2.getPerspectiveTransform(src_pts, dst)
        h, w = self.big.shape
        warped = cv2.warpPerspective(src, H, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full_like(src, 255), H, (w, h), flags=cv2.INTER_LINEAR)
        a = mask.astype(np.float32) / 255.0
        self.big = (a * warped + (1.0 - a) * self.big).astype(np.uint8)

    def add_tag_world(self, tag_id, size, T_world_cam, T_world_tag, **kw):
        """add_tag() with both poses given in a world frame."""
        self.add_tag(tag_id, size, inv_T(T_world_cam) @ T_world_tag, **kw)

    def render(self):
        small = cv2.resize(self.big, self.size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)


def camera_matrix(f=828.0, width=1280, height=720):
    """Ideal K: square pixels, principal point at the image centre (f = Reachy's ~828 px at 720p)."""
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """T_world_cam (OpenCV optical frame) for a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T
