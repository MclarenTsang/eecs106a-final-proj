"""YOLO + OpenCV 2D detection and monocular 3D obstacle localization on the floor plane.

Whiteboard math (3 steps, standard EECS 106A pinhole + rigid-body geometry):
  1. Pixel -> Camera ray:   r_cam = K^-1 [u, v, 1]^T   at bottom-center (u, v) = ((x1+x2)/2, y2)
  2. Ray -> Floor (Z = 0):  d_W = R_WC r_cam,  s = -p_WC,z / d_W,z,  P_floor = p_WC + s * d_W
  3. Distance to TurtleBot: dx = X - x_bot, dy = Y - y_bot,  dist = hypot(dx, dy)

Pure numpy + OpenCV at import time; `ultralytics` is imported lazily only when a `.pt`
model is loaded, and `.onnx` models run directly through `cv2.dnn` with no extra packages.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from eye_perception.obstacle_detector import FREE, OCCUPIED, UNKNOWN
from eye_perception.tag_localizer import R_CV_BODY, inv_T, make_T

# Standard 80-class COCO names for `.onnx` models exported without embedded metadata.
COCO_CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
)


@dataclass(frozen=True)
class YoloDetection:
    """One 2D bounding box in original image pixels `(x1, y1, x2, y2)`."""
    box: Tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    label: str = 'obstacle'


@dataclass(frozen=True)
class Obstacle3D:
    """3D obstacle localized from one 2D YOLO box, in world and TurtleBot frames."""
    label: str
    confidence: float
    box: Tuple[float, float, float, float]
    xyz: Tuple[float, float, float]                  # estimated 3D centroid (X, Y, Z) in W
    contact_xyz: Tuple[float, float, float]          # front ground-contact point (X, Y, 0) in W
    cam_xyz: Tuple[float, float, float]              # centroid in OpenCV optical frame (x right, y down, z depth)
    width_m: float                                   # estimated lateral width on floor (m)
    depth_m: float                                   # estimated footprint depth along view ray (m)
    height_m: float                                  # estimated vertical height above floor (m)
    yaw_rad: float                                   # viewing-ray azimuth in W, used to orient footprint
    reachy_distance_m: float = 0.0                   # flat floor distance from under Reachy's camera to (X, Y)
    distance_m: Optional[float] = None               # planar center-to-center distance from TurtleBot (m)
    clearance_m: Optional[float] = None              # front-contact clearance from TurtleBot perimeter (m)
    robot_rel_xy: Optional[Tuple[float, float]] = None  # (forward, left) in TurtleBot base_footprint (m)
    bearing_rad: Optional[float] = None              # angle from TurtleBot heading (+left, -right, rad)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_from_mount(height_m: float, pitch_deg: float, yaw_deg: float = 0.0,
                      roll_deg: float = 0.0, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    """Build `T_world_cam` (OpenCV optical frame -> floor world) without floor anchor tags.

    World axes: `x` forward along the reference direction (`yaw_deg = 0`), `y` left, `z` up,
    floor at `z = 0`. Positive `pitch_deg` tilts the camera downward toward the floor;
    positive `yaw_deg` pans counter-clockwise seen from above.
    """
    if height_m <= 0.0 or not math.isfinite(height_m):
        raise ValueError(f'camera height_m must be positive, got {height_m}')
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)
    roll = math.radians(roll_deg)
    r_world_body = _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
    r_world_cam = r_world_body @ R_CV_BODY.T
    return make_T(r_world_cam, [float(x), float(y), float(height_m)])


def parse_class_filter(classes: Optional[Iterable[str] | str]) -> Optional[set]:
    """Normalize a comma-separated string or iterable of class names/ids into a lowercase set."""
    if classes is None:
        return None
    if isinstance(classes, str):
        items = [part.strip().lower() for part in classes.split(',') if part.strip()]
    else:
        items = [str(part).strip().lower() for part in classes if str(part).strip()]
    return set(items) if items else None


def _class_allowed(class_id: int, label: str, allowed: Optional[set],
                   ignored: Optional[set]) -> bool:
    keys = {str(class_id), label.strip().lower()}
    if ignored and (keys & ignored):
        return False
    if allowed is not None and not (keys & allowed):
        return False
    return True


class YoloDetector:
    """2D object detector supporting Ultralytics YOLO (`.pt`) and OpenCV DNN (`.onnx`)."""

    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 iou_threshold: float = 0.45, imgsz: int = 640,
                 classes: Optional[Iterable[str] | str] = None,
                 ignore_classes: Optional[Iterable[str] | str] = None,
                 class_names: Sequence[str] = COCO_CLASSES):
        if not model_path:
            raise ValueError('model_path is required for YoloDetector')
        self.model_path = str(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.allowed = parse_class_filter(classes)
        self.ignored = parse_class_filter(ignore_classes)
        self.class_names = tuple(class_names)
        self._backend = 'onnx' if self.model_path.lower().endswith('.onnx') else 'ultralytics'
        self._model = None
        self._net = None

    def _load(self):
        if self._backend == 'onnx':
            if self._net is None:
                self._net = cv2.dnn.readNetFromONNX(self.model_path)
        else:
            if self._model is None:
                try:
                    from ultralytics import YOLO
                except ImportError as exc:
                    raise RuntimeError(
                        'Install ultralytics (`pip install ultralytics`) for .pt models, '
                        'or export an .onnx model to run with OpenCV DNN only.'
                    ) from exc
                self._model = YOLO(self.model_path)

    def _label_of(self, class_id: int, names=None) -> str:
        if isinstance(names, dict) and class_id in names:
            return str(names[class_id])
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        if 0 <= class_id < len(self.class_names):
            return str(self.class_names[class_id])
        return f'class_{class_id}'

    def detect(self, image: np.ndarray) -> List[YoloDetection]:
        """Return filtered `YoloDetection` boxes in pixel coordinates `(x1, y1, x2, y2)`."""
        if image is None or image.size == 0:
            return []
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        self._load()
        if self._backend == 'onnx':
            return self._detect_onnx(bgr)
        return self._detect_ultralytics(bgr)

    __call__ = detect

    def _detect_ultralytics(self, bgr: np.ndarray) -> List[YoloDetection]:
        results = self._model.predict(
            source=bgr, conf=self.conf_threshold, iou=self.iou_threshold,
            imgsz=self.imgsz, verbose=False
        )
        if not results:
            return []
        res = results[0]
        names = getattr(res, 'names', None) or getattr(self._model, 'names', None)
        boxes = getattr(res, 'boxes', None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = np.asarray(boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, 'cpu') else boxes.xyxy,
                          dtype=float)
        confs = np.asarray(boxes.conf.cpu().numpy() if hasattr(boxes.conf, 'cpu') else boxes.conf,
                           dtype=float).ravel()
        clss = np.asarray(boxes.cls.cpu().numpy() if hasattr(boxes.cls, 'cpu') else boxes.cls,
                          dtype=int).ravel()
        out = []
        for box, conf, cid in zip(xyxy, confs, clss):
            label = self._label_of(int(cid), names)
            if conf >= self.conf_threshold and _class_allowed(int(cid), label, self.allowed, self.ignored):
                out.append(YoloDetection((float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                                         float(conf), int(cid), label))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

    def _detect_onnx(self, bgr: np.ndarray) -> List[YoloDetection]:
        """Letterbox to `imgsz x imgsz`, run OpenCV DNN, and decode YOLOv8/v11 or YOLOv5 outputs."""
        h, w = bgr.shape[:2]
        scale = min(self.imgsz / max(h, 1), self.imgsz / max(w, 1))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (self.imgsz - nw) / 2.0, (self.imgsz - nh) / 2.0
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        ix, iy = int(round(pad_x)), int(round(pad_y))
        canvas[iy:iy + nh, ix:ix + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (self.imgsz, self.imgsz),
                                     swapRB=True, crop=False)
        self._net.setInput(blob)
        raw = self._net.forward()
        pred = np.asarray(raw[0] if isinstance(raw, (list, tuple)) else raw, dtype=float)
        if pred.ndim == 3:
            pred = pred[0]
        # YOLOv8/v11 exports shape (4 + nc, N); YOLOv5 exports (N, 5 + nc).
        if pred.ndim != 2:
            return []
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 4 + max(len(self.class_names), 256):
            pred = pred.T
            scores_all = pred[:, 4:]
        elif pred.shape[1] >= 6:
            scores_all = pred[:, 4:5] * pred[:, 5:]
        else:
            return []

        class_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(len(pred)), class_ids]
        keep = confs >= self.conf_threshold
        if not np.any(keep):
            return []
        pred, class_ids, confs = pred[keep], class_ids[keep], confs[keep]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = np.clip((cx - bw / 2.0 - ix) / scale, 0.0, w - 1.0)
        y1 = np.clip((cy - bh / 2.0 - iy) / scale, 0.0, h - 1.0)
        x2 = np.clip((cx + bw / 2.0 - ix) / scale, 0.0, w - 1.0)
        y2 = np.clip((cy + bh / 2.0 - iy) / scale, 0.0, h - 1.0)
        nms_boxes = [[float(a), float(b), float( max(1.0, c - a)), float(max(1.0, d - b))]
                     for a, b, c, d in zip(x1, y1, x2, y2)]
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return []
        out = []
        for idx in np.asarray(indices).ravel():
            cid = int(class_ids[idx])
            conf = float(confs[idx])
            label = self._label_of(cid)
            if _class_allowed(cid, label, self.allowed, self.ignored):
                out.append(YoloDetection((float(x1[idx]), float(y1[idx]),
                                          float(x2[idx]), float(y2[idx])),
                                         conf, cid, label))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out


def camera_ray(pixel: Sequence[float], K: np.ndarray, dist: Optional[np.ndarray],
               T_world_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(origin_world, unit_direction_world)` for a pixel `(u, v)`."""
    K_arr = np.asarray(K, dtype=float).reshape(3, 3)
    dist_arr = np.zeros(5) if dist is None or len(dist) == 0 else np.asarray(dist, dtype=float)
    pt = np.array([[[float(pixel[0]), float(pixel[1])]]], dtype=float)
    undist = cv2.undistortPoints(pt, K_arr, dist_arr)[0, 0]
    ray_world = T_world_cam[:3, :3] @ np.array([undist[0], undist[1], 1.0], dtype=float)
    norm = float(np.linalg.norm(ray_world))
    if not math.isfinite(norm) or norm <= 1e-12:
        return T_world_cam[:3, 3].copy(), np.zeros(3)
    return T_world_cam[:3, 3].copy(), ray_world / norm


def project_pixel_to_floor(pixel: Sequence[float], K: np.ndarray,
                           dist: Optional[np.ndarray], T_world_cam: np.ndarray,
                           *, plane_z: float = 0.0, min_downward: float = 0.05,
                           max_range: float = 8.0) -> Optional[np.ndarray]:
    """Intersect the ray through `pixel = (u, v)` with the horizontal plane `Z = plane_z`.

    Returns `np.array([X, Y, plane_z])` in `world`, or `None` if the camera is below the
    plane, the ray points near/above the horizon, or the hit exceeds `max_range`.
    """
    T_world_cam = np.asarray(T_world_cam, dtype=float)
    origin, direction = camera_ray(pixel, K, dist, T_world_cam)
    dz_cam = float(origin[2] - plane_z)
    if not math.isfinite(dz_cam) or dz_cam <= 1e-4:
        return None
    if not np.isfinite(direction).all() or -direction[2] < min_downward:
        return None
    scale = -dz_cam / direction[2]
    if scale <= 0.0 or not math.isfinite(scale):
        return None
    hit = origin + scale * direction
    hit[2] = float(plane_z)
    if float(np.hypot(hit[0] - origin[0], hit[1] - origin[1])) > max_range:
        return None
    return hit


def _overlaps_tag(box: Tuple[float, float, float, float],
                  ignore_tags: Sequence[np.ndarray]) -> bool:
    """True when a tag polygon center lies inside `box` and occupies a major share of it."""
    if not ignore_tags:
        return False
    x1, y1, x2, y2 = box
    box_area = max((x2 - x1) * (y2 - y1), 1.0)
    for corners in ignore_tags:
        pts = np.asarray(corners, dtype=float).reshape(-1, 2)
        cx, cy = pts.mean(axis=0)
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            tx1, ty1 = pts.min(axis=0)
            tx2, ty2 = pts.max(axis=0)
            tag_area = max((tx2 - tx1) * (ty2 - ty1), 0.0)
            if tag_area >= 0.25 * box_area:
                return True
    return False


def localize_detections(
    detections: Sequence[YoloDetection],
    image_shape: Tuple[int, ...],
    K: np.ndarray,
    T_world_cam: np.ndarray,
    *,
    dist: Optional[np.ndarray] = None,
    robot_pose: Optional[Sequence[float]] = None,
    robot_radius: float = 0.105,
    self_filter_radius: float = 0.18,
    arena: Optional[Tuple[float, float]] = None,
    ignore_tags: Sequence[np.ndarray] = (),
    center_shift: bool = True,
    max_range: float = 6.0,
    max_footprint: float = 1.20,
    min_footprint: float = 0.04,
) -> List[Obstacle3D]:
    """Convert 2D `YoloDetection` boxes into 3D `Obstacle3D` poses and TurtleBot distances.

    - Ground contact `(X_c, Y_c, 0)` comes from intersecting the bottom-center pixel
      `((x1 + x2) / 2, y2)` with `Z = 0`.
    - Width `width_m` comes from projecting `(x1, y2)` and `(x2, y2)` onto `Z = 0`
      (falling back to pinhole scale at the contact depth).
    - Height `height_m` comes from intersecting the top-center ray `((x1 + x2) / 2, y1)`
      with the vertical front plane passing through `(X_c, Y_c, 0)`.
    - Centroid `xyz = (X, Y, Z)` shifts half of `depth_m` behind the front contact edge
      along the camera's horizontal viewing ray (when `center_shift=True`), with `Z = height_m / 2`.
    """
    if not detections or T_world_cam is None or K is None:
        return []
    height_px, width_px = image_shape[:2]
    K_arr = np.asarray(K, dtype=float).reshape(3, 3)
    T_world_cam = np.asarray(T_world_cam, dtype=float)
    T_cam_world = inv_T(T_world_cam)
    cam_origin = T_world_cam[:3, 3]

    rx = ry = ryaw = None
    if robot_pose is not None and len(robot_pose) >= 2 and np.isfinite(robot_pose[:2]).all():
        rx, ry = float(robot_pose[0]), float(robot_pose[1])
        if len(robot_pose) >= 3 and math.isfinite(robot_pose[2]):
            ryaw = float(robot_pose[2])

    obstacles: List[Obstacle3D] = []
    for det in detections:
        x1, y1, x2, y2 = det.box
        x1 = float(np.clip(x1, 0.0, width_px - 1.0))
        x2 = float(np.clip(x2, 0.0, width_px - 1.0))
        y1 = float(np.clip(y1, 0.0, height_px - 1.0))
        y2 = float(np.clip(y2, 0.0, height_px - 1.0))
        if x2 - x1 < 4.0 or y2 - y1 < 4.0:
            continue
        if _overlaps_tag((x1, y1, x2, y2), ignore_tags):
            continue

        u_mid = 0.5 * (x1 + x2)
        contact = project_pixel_to_floor((u_mid, y2), K_arr, dist, T_world_cam, max_range=max_range)
        if contact is None:
            continue

        ray_xy = contact[:2] - cam_origin[:2]
        horiz_dist = float(np.hypot(ray_xy[0], ray_xy[1]))
        if horiz_dist > 1e-6:
            h_hat = ray_xy / horiz_dist
            ray_yaw = math.atan2(h_hat[1], h_hat[0])
        else:
            h_hat = np.array([1.0, 0.0])
            ray_yaw = 0.0

        # Estimate physical width on the floor plane.
        p_left = project_pixel_to_floor((x1, y2), K_arr, dist, T_world_cam, max_range=max_range * 1.5)
        p_right = project_pixel_to_floor((x2, y2), K_arr, dist, T_world_cam, max_range=max_range * 1.5)
        if p_left is not None and p_right is not None:
            raw_w = float(np.linalg.norm(p_right[:2] - p_left[:2]))
        else:
            cam_contact = T_cam_world[:3, :3] @ contact + T_cam_world[:3, 3]
            raw_w = (x2 - x1) * max(float(cam_contact[2]), 0.1) / max(float(K_arr[0, 0]), 1.0)
        width_m = float(np.clip(raw_w, min_footprint, max_footprint))
        depth_m = float(np.clip(width_m, min_footprint, min(max_footprint, 0.50)))

        # Estimate physical height where the top-center ray crosses the vertical plane at `contact`.
        _, d_top = camera_ray((u_mid, y1), K_arr, dist, T_world_cam)
        denom = float(np.dot(d_top[:2], h_hat))
        if horiz_dist > 1e-6 and denom > 1e-6:
            s_top = horiz_dist / denom
            z_top = float(cam_origin[2] + s_top * d_top[2])
            height_m = float(np.clip(max(0.02, z_top), 0.02, 1.50))
        else:
            height_m = width_m

        shift = 0.5 * depth_m if center_shift else 0.0
        cx = float(contact[0] + shift * h_hat[0])
        cy = float(contact[1] + shift * h_hat[1])
        cz = 0.5 * height_m

        if arena is not None:
            aw, ah = float(arena[0]), float(arena[1])
            if not (0.0 <= contact[0] <= aw and 0.0 <= contact[1] <= ah):
                continue

        # Suppress detections that land on top of the TurtleBot itself.
        if rx is not None and ry is not None and self_filter_radius > 0.0:
            if (math.hypot(contact[0] - rx, contact[1] - ry) <= self_filter_radius or
                    math.hypot(cx - rx, cy - ry) <= self_filter_radius):
                continue

        xyz = (cx, cy, cz)
        contact_xyz = (float(contact[0]), float(contact[1]), 0.0)
        cam_pt = T_cam_world[:3, :3] @ np.array(xyz) + T_cam_world[:3, 3]
        cam_xyz = (float(cam_pt[0]), float(cam_pt[1]), float(cam_pt[2]))
        reachy_dist = float(math.hypot(cx - float(cam_origin[0]), cy - float(cam_origin[1])))

        dist_m = clear_m = bearing = rel_xy = None
        if rx is not None and ry is not None:
            dx, dy = cx - rx, cy - ry
            dist_m = float(math.hypot(dx, dy))
            clear_m = float(max(0.0, math.hypot(contact[0] - rx, contact[1] - ry) - robot_radius))
            if ryaw is not None:
                c, s = math.cos(ryaw), math.sin(ryaw)
                rel_f = float(c * dx + s * dy)
                rel_l = float(-s * dx + c * dy)
                rel_xy = (rel_f, rel_l)
                bearing = float(math.atan2(rel_l, rel_f))

        obstacles.append(Obstacle3D(
            label=det.label,
            confidence=det.confidence,
            box=(x1, y1, x2, y2),
            xyz=xyz,
            contact_xyz=contact_xyz,
            cam_xyz=cam_xyz,
            width_m=width_m,
            depth_m=depth_m,
            height_m=height_m,
            yaw_rad=ray_yaw,
            reachy_distance_m=reachy_dist,
            distance_m=dist_m,
            clearance_m=clear_m,
            robot_rel_xy=rel_xy,
            bearing_rad=bearing,
        ))
    return obstacles


def yolo_obstacle_grid(obstacles: Sequence[Obstacle3D], arena: Tuple[float, float],
                       resolution: float, seen: Optional[np.ndarray] = None) -> np.ndarray:
    """Rasterize `Obstacle3D` footprints into an `int8` grid (`100` blocked, `0` free, `-1` unseen)."""
    nx, ny = (int(round(a / resolution)) for a in arena)
    grid = np.full((ny, nx), FREE if seen is None else UNKNOWN, dtype=np.int8)
    if seen is not None:
        grid[np.asarray(seen, dtype=bool)] = FREE
    if not obstacles:
        return grid
    xs = (np.arange(nx) + 0.5) * resolution
    ys = (np.arange(ny) + 0.5) * resolution
    X, Y = np.meshgrid(xs, ys)
    for obs in obstacles:
        ox, oy, _ = obs.xyz
        c, s = math.cos(obs.yaw_rad), math.sin(obs.yaw_rad)
        # Along viewing ray (`u`) is `depth_m`; across viewing ray (`v`) is `width_m`.
        u = c * (X - ox) + s * (Y - oy)
        v = -s * (X - ox) + c * (Y - oy)
        half_d = max(obs.depth_m / 2.0, resolution * 0.5)
        half_w = max(obs.width_m / 2.0, resolution * 0.5)
        grid[(np.abs(u) <= half_d) & (np.abs(v) <= half_w)] = OCCUPIED
    return grid


def objects_json(stamp: float, obstacles: Sequence[Obstacle3D]) -> str:
    """The /eye/objects message: labelled detections in `world` as JSON, floats to 3 decimals."""
    return json.dumps({
        'stamp': round(float(stamp), 3),
        'frame': 'world',
        'objects': [{'label': o.label, 'confidence': round(float(o.confidence), 3),
                     'x': round(float(o.xyz[0]), 3), 'y': round(float(o.xyz[1]), 3),
                     'z': round(float(o.xyz[2]), 3),
                     'radius': round(max(o.width_m, o.depth_m) / 2.0, 3)} for o in obstacles],
    })


def _draw_badge(image: np.ndarray, lines: Sequence[str], x: int, y: int,
                accent_bgr: Tuple[int, int, int], scale: float,
                occupied: List[Tuple[int, int, int, int]]) -> None:
    """Draw a clean dark semi-transparent card with crisp 1px text, avoiding overlaps."""
    if not lines:
        return
    h_img, w_img = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1 if scale < 0.72 else 2
    pad_x, pad_y, line_gap = 7, 5, 5

    sizes = [cv2.getTextSize(t, font, scale, thickness) for t in lines]
    box_w = max(sz[0][0] for sz in sizes) + 2 * pad_x + 4
    line_h = max(sz[0][1] for sz in sizes)
    base_h = max(sz[1] for sz in sizes)
    step_y = line_h + base_h + line_gap
    box_h = len(lines) * line_h + (len(lines) - 1) * (base_h + line_gap) + base_h + 2 * pad_y

    x = int(np.clip(x, 6, max(6, w_img - box_w - 6)))
    y = int(np.clip(y, 6, max(6, h_img - box_h - 6)))

    # Nudge downward if this card overlaps an already-placed card (e.g. HUD or nearby box).
    for _ in range(8):
        blocker = next((oy2 for ox1, oy1, ox2, oy2 in occupied
                        if x < ox2 + 4 and x + box_w > ox1 - 4
                        and y < oy2 + 4 and y + box_h > oy1 - 4), None)
        if blocker is None:
            break
        if blocker + 4 + box_h <= h_img - 6:
            y = blocker + 4
        else:
            break

    x2, y2 = min(w_img, x + box_w), min(h_img, y + box_h)
    roi = image[y:y2, x:x2]
    if roi.size > 0:
        dark = np.full_like(roi, 24)
        cv2.addWeighted(dark, 0.75, roi, 0.25, 0.0, dst=roi)
    cv2.rectangle(image, (x, y), (x2 - 1, y2 - 1), accent_bgr, 1, cv2.LINE_AA)
    cv2.rectangle(image, (x, y), (min(x2 - 1, x + 3), y2 - 1), accent_bgr, -1)

    cy = y + pad_y + line_h
    for idx, text in enumerate(lines):
        color = accent_bgr if idx == 0 else (245, 245, 245)
        cv2.putText(image, text, (x + pad_x + 4, cy), font, scale, color, thickness, cv2.LINE_AA)
        cy += step_y

    occupied.append((x, y, x2, y2))


def draw_yolo_overlay(image: np.ndarray, obstacles: Sequence[Obstacle3D],
                      header_lines: Sequence[str] = (), xyz_frame: str = 'world',
                      xyz_transform=None) -> np.ndarray:
    """Annotate an image with 2D YOLO boxes, ground-contact dots, 3D XYZ, and TurtleBot distance.

    `xyz_transform` (W point -> (X, Y, Z)) and `xyz_frame` let a caller print XYZ in another frame,
    e.g. with an anchor tag as the origin.
    """
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    h_img, _ = out.shape[:2]
    scale = float(np.clip(h_img / 1350.0, 0.44, 0.72))
    accent = (0, 210, 255)

    # Pass 1: draw boxes and ground-contact dots underneath all text cards.
    for obs in obstacles:
        x1, y1, x2, y2 = (int(round(v)) for v in obs.box)
        u_mid = int(round(0.5 * (obs.box[0] + obs.box[2])))
        cv2.rectangle(out, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)
        cv2.circle(out, (u_mid, y2), 5, (40, 70, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (u_mid, y2), 5, (255, 255, 255), 1, cv2.LINE_AA)

    # Pass 2: draw HUD and non-overlapping label cards on top.
    occupied: List[Tuple[int, int, int, int]] = []
    if header_lines:
        _draw_badge(out, list(header_lines), 10, 10, (220, 220, 220), scale * 1.05, occupied)

    for obs in obstacles:
        x1, y1, _, _ = (int(round(v)) for v in obs.box)
        X, Y, Z = xyz_transform(obs.xyz) if xyz_transform is not None else obs.xyz
        card_lines = [
            f'{obs.label} {int(round(obs.confidence * 100))}%',
            f'from Reachy: {obs.reachy_distance_m:.2f} m',
        ]
        if xyz_transform is not None:
            card_lines.append(f'from {xyz_frame}: {math.hypot(X, Y):.2f} m')
        if obs.distance_m is not None:
            deg = f' ({math.degrees(obs.bearing_rad):+.0f} deg)' if obs.bearing_rad is not None else ''
            card_lines.append(f'from TBot: {obs.distance_m:.2f} m{deg}')
        card_lines.append(f'{xyz_frame} XYZ: ({X:+.2f}, {Y:+.2f}, {Z:.2f}) m')

        card_est_h = int((26 * len(card_lines)) * scale / 0.5)
        pref_y = y1 - card_est_h - 4 if y1 > card_est_h + 14 else y1 + 6
        _draw_badge(out, card_lines, x1, pref_y, accent, scale, occupied)

    return out
