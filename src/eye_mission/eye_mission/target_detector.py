"""Locate a coloured demonstration object in world coordinates."""
import math
import re

import cv2
import numpy as np

from eye_mission.command_parser import parse


TARGETS = {
    'red ball': ('red ball', 'red sphere'),
    'blue ball': ('blue ball', 'blue sphere'),
    'red box': ('red box', 'red cube'),
    'blue box': ('blue box', 'blue cube'),
}
_COLOURS = {'red': ((0, 10), (170, 179)), 'blue': ((95, 135),)}


def spoken_target(text):
    """Accept an explicit request and reject ambiguous or negated utterances."""
    normalized = text.lower().replace('’', "'")
    if re.search(r"\b(?:not|never|don't|cancel|stop)\b", normalized):
        return None
    if not re.search(r'\b(?:find|go to|head to|take me to)\b', normalized):
        return None
    return parse(normalized, TARGETS)


def locate(image, name, optical_to_world, intrinsics, distortion=None, *,
           ball_radius=0.04, min_area=80, arena=(3.0, 2.0)):
    """Return (x, y) for a single matching object in a BGR image, or None.

    Ball diameter must be known. Boxes use the bottom of the visible silhouette
    as a floor contact. Camera pose and intrinsics must describe the same image.
    """
    if name not in TARGETS:
        return None
    colour, shape = name.split()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in _COLOURS[colour]:
        mask |= cv2.inRange(hsv, (lo, 110, 65), (hi, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    rows, cols = mask.shape
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < min_area or x == 0 or y == 0 or x + w >= cols or y + h >= rows:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * area / (perimeter * perimeter)
        corners = len(cv2.approxPolyDP(contour, 0.035 * perimeter, True))
        if shape == 'ball':
            if circularity < 0.72 or corners < 5 or not 0.72 <= w / h <= 1.38:
                continue
            pixel, height = cv2.minEnclosingCircle(contour)[0], ball_radius
        else:
            if not 4 <= corners <= 6 or (corners > 4 and circularity > 0.82):
                continue
            edge = contour[:, 0, :]
            lower = edge[edge[:, 1] >= y + h - 3]
            pixel, height = (float(np.median(lower[:, 0])), float(lower[:, 1].max())), 0.0
        ray = cv2.undistortPoints(np.array([[pixel]], dtype=float), intrinsics, distortion)[0, 0]
        direction = optical_to_world[:3, :3] @ np.r_[ray, 1.0]
        origin = optical_to_world[:3, 3]
        if direction[2] >= -1e-6:
            continue
        distance = (height - origin[2]) / direction[2]
        ground = origin[:2] + distance * direction[:2]
        if distance > 0 and np.all((0 <= ground) & (ground <= arena)):
            candidates.append(tuple(map(float, ground)))
    # The mission should never pick between multiple plausible objects.
    return candidates[0] if len(candidates) == 1 else None
