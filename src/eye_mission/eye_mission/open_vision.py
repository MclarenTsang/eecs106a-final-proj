"""Local text-conditioned detection and calibrated floor-contact estimates."""
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from eye_mission.mission import APPROACH, approach_point


RAW_SCORE = 0.10
MIN_SCORE = 0.20
MIN_OTHER_SCORE = 0.15
SAME_OBJECT_IOU = 0.50
FRAME_BORDER = 3
MAX_FOOTPRINT = 0.60  # metres, apparent diagonal when the entire box is projected to the floor
MIN_FOOTPRINT = 0.015
MIN_DOWNWARD = 0.12   # reject nearly horizontal rays
ARENA_MARGIN = 0.16  # metres, keep the approach goal inside the planning area
FOOTPRINT_CLEARANCE = 0.16  # metres, robot radius allowance beyond the projected box
IMAGE_SIZES = (480, 640, 960)
DEFAULT_IMAGE_SIZE = 640

# Ranges are in OpenCV's 0–179 hue scale. Saturation and brightness are checked separately.
_HUES = {'red': ((0, 9), (170, 179)), 'orange': ((10, 21),), 'yellow': ((22, 36),),
         'green': ((37, 85),), 'blue': ((86, 130),), 'purple': ((131, 153),),
         'pink': ((154, 169),)}
_ACHROMATIC = {'black', 'white', 'gray', 'grey'}
_COLOUR = re.compile(r'^(?:(?:small|large|big|little|tiny|medium|light|dark|bright) )*('
                     + '|'.join(sorted(_HUES.keys() | _ACHROMATIC)) + r')(?= )')


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original pixels
    score: float


@dataclass(frozen=True)
class TargetEstimate:
    status: str
    contact: tuple[float, float] | None = None
    footprint: tuple[tuple[float, float], ...] = ()


class Owlv2Predictor:
    """A BGR image and a single object phrase in, original-pixel detections out."""

    def __init__(self, model_dir, image_size=DEFAULT_IMAGE_SIZE):
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.is_dir():
            raise ValueError(f'OWLv2 model directory does not exist: {self.model_dir}')
        if image_size not in IMAGE_SIZES:
            raise ValueError(f'OWLv2 image size must be one of {IMAGE_SIZES}.')
        self.image_size = image_size
        self._model = None

    def load(self):
        """Load the weights once so a service can prepare before accepting commands."""
        if self._model is not None:
            return
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as exc:
            raise RuntimeError('Install requirements-open-vision.txt for OWLv2 inference.') from exc
        torch.set_num_threads(min(6, torch.get_num_threads()))
        self._torch = torch
        self._processor = Owlv2Processor.from_pretrained(self.model_dir, local_files_only=True,
                                                         use_fast=False)
        self._processor.image_processor.size = dict(height=self.image_size, width=self.image_size)
        self._model = Owlv2ForObjectDetection.from_pretrained(
            self.model_dir, local_files_only=True, use_safetensors=True).eval()

    def __call__(self, bgr, phrase):
        self.load()
        prompt = f'a photo of a {phrase}'
        tokens = self._processor.tokenizer(prompt, truncation=False, verbose=False)['input_ids']
        if len(tokens) > self._model.config.text_config.max_position_embeddings:
            raise ValueError('That description is too long for OWLv2. Use fewer or shorter words.')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        query = [[prompt]]
        inputs = self._processor(text=query, images=rgb, return_tensors='pt')
        with self._torch.inference_mode():
            outputs = self._model(**inputs, interpolate_pos_encoding=self.image_size != 960)
            result = self._processor.post_process_grounded_object_detection(
                outputs, threshold=RAW_SCORE, target_sizes=[bgr.shape[:2]], text_labels=query)[0]
        return [Detection(tuple(box), score)
                for box, score in zip(result['boxes'].tolist(), result['scores'].tolist())]


def _iou(left, right):
    x1, y1, x2, y2 = left
    u1, v1, u2, v2 = right
    overlap = max(0.0, min(x2, u2) - max(x1, u1)) * max(0.0, min(y2, v2) - max(y1, v1))
    return overlap / ((x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - overlap)


def _valid_detection(detection):
    x1, y1, x2, y2 = detection.box
    return (np.isfinite([x1, y1, x2, y2, detection.score]).all() and
            x2 > x1 and y2 > y1 and 0 <= detection.score <= 1)


def _project_to_floor(pixel, optical_to_world, intrinsics, distortion):
    ray = cv2.undistortPoints(np.array([[pixel]], dtype=float), intrinsics, distortion)[0, 0]
    direction = optical_to_world[:3, :3] @ np.r_[ray, 1.0]
    origin = optical_to_world[:3, 3]
    if (not np.isfinite(direction).all() or direction[2] >= -1e-6 or
            -direction[2] < MIN_DOWNWARD * np.linalg.norm(direction)):
        return None
    distance = -origin[2] / direction[2]
    ground = origin[:2] + distance * direction[:2]
    if distance > 0 and np.isfinite(ground).all():
        return tuple(map(float, ground))
    return None


def colour_match(image, phrase, detection):
    """Check explicit leading colour evidence in the central portion of a box."""
    match = _COLOUR.match(phrase)
    if match is None:
        return None
    if not _valid_detection(detection):
        return False
    colour = match[1]
    x1, y1, x2, y2 = detection.box
    width, height = x2 - x1, y2 - y1
    left = max(0, math.ceil(x1 + 0.20 * width))
    right = min(image.shape[1], math.floor(x2 - 0.20 * width))
    top = max(0, math.ceil(y1 + 0.20 * height))
    bottom = min(image.shape[0], math.floor(y2 - 0.20 * height))
    if right - left < 4 or bottom - top < 4:
        return False
    h, s, v = np.moveaxis(cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV), -1, 0)
    if colour == 'black':
        supported = v <= 65
    elif colour == 'white':
        supported = (s <= 45) & (v >= 185)
    elif colour in ('gray', 'grey'):
        supported = (s <= 45) & (v > 65) & (v < 185)
    else:
        hue_matches = np.logical_or.reduce([(lo <= h) & (h <= hi) for lo, hi in _HUES[colour]])
        supported = hue_matches & (s >= (65 if colour == 'pink' else 80)) & (v >= 55)
    return bool(supported.mean() >= 0.30)


def _floor_contact(box, image_shape, optical_to_world, intrinsics, distortion, arena):
    height, width = image_shape[:2]
    x1, y1, x2, y2 = box
    if (not (FRAME_BORDER <= x1 < x2 <= width - 1 - FRAME_BORDER and
             FRAME_BORDER <= y1 < y2 <= height - 1 - FRAME_BORDER) or
            min(x2 - x1, y2 - y1) < 8):
        return None
    pixels = (((x1 + x2) / 2, y2), (x1, y1), (x2, y1), (x2, y2), (x1, y2))
    contact, *corners = [_project_to_floor(pixel, optical_to_world, intrinsics, distortion)
                         for pixel in pixels]
    if contact is None or any(corner is None for corner in corners):
        return None
    diagonal = max(math.dist(corners[0], corners[2]), math.dist(corners[1], corners[3]))
    if not MIN_FOOTPRINT <= diagonal <= MAX_FOOTPRINT:
        return None
    if all(0 <= xy <= side for xy, side in zip(contact, arena)):
        return contact, tuple(corners)
    return None


def validate_calibration(optical_to_world, intrinsics, distortion, arena):
    """Check the supplied optical pose, pixel calibration, and arena dimensions."""
    if optical_to_world.shape != (4, 4):
        raise ValueError('Calibration needs a 4×4 optical-to-world transform.')
    rotation = optical_to_world[:3, :3]
    if (not np.isfinite(optical_to_world).all() or
            not np.allclose(optical_to_world[3], [0, 0, 0, 1]) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            not math.isclose(np.linalg.det(rotation), 1.0, abs_tol=1e-5) or
            optical_to_world[2, 3] <= 0):
        raise ValueError('Calibration needs a rigid optical-to-world transform above the floor.')
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or
            not np.allclose(intrinsics[2], [0, 0, 1]) or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0 or
            (distortion is not None and
             (distortion.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(distortion).all()))):
        raise ValueError('Calibration needs valid OpenCV intrinsics and distortion coefficients.')
    if len(arena) != 2 or not np.isfinite(arena).all() or min(arena) <= 2 * ARENA_MARGIN:
        raise ValueError('Calibration needs a positive arena width and height in metres.')


def isolate(detections, image, phrase):
    """Pick the one credible match for a phrase, or say why there is not exactly one.

    Returns (status, detection): 'isolated' with the best detection, else 'low_confidence',
    'colour_mismatch' or 'ambiguous' with None.
    """
    ordered = sorted(filter(_valid_detection, detections), key=lambda item: item.score, reverse=True)
    if not ordered or ordered[0].score < MIN_SCORE:
        return 'low_confidence', None
    matching = [item for item in ordered if item.score >= MIN_OTHER_SCORE and
                colour_match(image, phrase, item) is not False]
    if not matching or matching[0].score < MIN_SCORE:
        return 'colour_mismatch', None
    best = matching[0]
    if any(_iou(best.box, other.box) < SAME_OBJECT_IOU for other in matching[1:]):
        return 'ambiguous', None
    return 'isolated', best


def estimate_target(detections, image, optical_to_world, intrinsics, distortion=None, *,
                    arena=(3.0, 2.0), phrase=''):
    """Require a single credible, unclipped, compact floor-standing target."""
    validate_calibration(optical_to_world, intrinsics, distortion, arena)
    status, best = isolate(detections, image, phrase)
    if best is None:
        return TargetEstimate(status)
    projection = _floor_contact(best.box, image.shape, optical_to_world, intrinsics, distortion, arena)
    return TargetEstimate('located', *projection) if projection is not None else TargetEstimate('unsafe_contact')


def reachable_contact(estimate, pose, arena):
    """Check that the existing mission can approach from the robot's current side."""
    contact = estimate.contact
    if contact is None or math.dist(contact, pose[:2]) < APPROACH:
        return False
    goal = approach_point(contact, pose)
    if not all(ARENA_MARGIN <= xy <= side - ARENA_MARGIN for xy, side in zip(goal, arena)):
        return False
    distance = cv2.pointPolygonTest(np.asarray(estimate.footprint, dtype=np.float32), goal, True)
    return distance <= -FOOTPRINT_CLEARANCE
