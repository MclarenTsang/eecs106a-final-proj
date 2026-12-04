"""Turn the operator's isolated pixel box into a floor position. Pure Python, no ROS.

The laptop app isolates one object in Reachy's image and the bridge relays its box as a JSON
string on /eye/operator_target. The detector takes 1-3 s per frame, so the box describes an
older frame: `PoseBuffer` keeps the last few seconds of camera poses to look up the one from
that moment (the head is held still while the object is isolated, so the nearest pose is the
right one). `locate_box` then does what `estimate_target` does after it has picked its
detection, and `TargetResolver` holds one target until ROS has everything it needs to place it.
"""
import json
import math
from dataclasses import dataclass

import numpy as np

from eye_mission.open_vision import (TargetEstimate, _floor_contact, reachable_contact,
                                     validate_calibration)

MAX_PHRASE = 48         # characters
POSE_WINDOW = 6.0       # s of camera poses kept
POSE_TOLERANCE = 0.5    # s, how far a pose may be from the box's frame
RESOLVE_WAIT = 3.0      # s, how long to wait for a pose, camera info and a fresh robot state


@dataclass(frozen=True)
class OperatorTarget:
    phrase: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in full-resolution pixels
    score: float
    stamp_ns: int                           # the frame's capture time, ROS clock


def _number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(value))


def parse_target(text):
    """The /eye/operator_target JSON as an OperatorTarget, or None if anything is wrong."""
    try:
        data = json.loads(text)
        phrase, box, score, stamp = data['phrase'], data['box'], data['score'], data['stamp_ns']
    except (TypeError, ValueError, KeyError, RecursionError):
        return None
    if not isinstance(phrase, str) or not 0 < len(phrase.strip()) <= MAX_PHRASE:
        return None
    if not isinstance(box, list) or len(box) != 4 or not all(map(_number, box)):
        return None
    if not (box[2] > box[0] and box[3] > box[1] and _number(score)):
        return None
    if not isinstance(stamp, int) or isinstance(stamp, bool):
        return None
    return OperatorTarget(phrase.strip(), tuple(map(float, box)), float(score), stamp)


class PoseBuffer:
    """Camera poses keyed by capture time (ns), the last `window` seconds before the newest."""

    def __init__(self, window=POSE_WINDOW):
        self.window_ns = int(window * 1e9)
        self._items = []

    def add(self, stamp_ns, pose):
        self._items.append((stamp_ns, pose))
        oldest = max(stamp for stamp, _ in self._items) - self.window_ns
        self._items = [item for item in self._items if item[0] >= oldest]

    def nearest(self, stamp_ns, tolerance=POSE_TOLERANCE):
        """The pose closest in time to `stamp_ns` if within `tolerance` seconds, else None."""
        if not self._items:
            return None
        stamp, pose = min(self._items, key=lambda item: abs(item[0] - stamp_ns))
        return pose if abs(stamp - stamp_ns) <= tolerance * 1e9 else None


def locate_box(box, image_size, optical_to_world, intrinsics, distortion, arena):
    """Floor contact and footprint of one already-isolated box (`image_size` is width, height).

    Same checks as `estimate_target` after it picks its detection: the calibration is valid
    (raises ValueError if not), and the box is unclipped, a plausible size on the floor and
    inside the arena. Status is 'located' or 'unsafe_contact'.
    """
    validate_calibration(optical_to_world, intrinsics, distortion, arena)
    width, height = image_size
    projection = _floor_contact(box, (height, width), optical_to_world, intrinsics,
                                distortion, arena)
    return TargetEstimate('located', *projection) if projection is not None else TargetEstimate('unsafe_contact')


def camera_calibration(info):
    """(image_size, intrinsics, distortion) from a CameraInfo-like message, or None if unusable."""
    if info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial'):
        return None
    try:
        intrinsics = np.asarray(info.k, dtype=float).reshape(3, 3)
    except ValueError:
        return None
    if not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
        return None
    return (info.width, info.height), intrinsics, np.asarray(info.d, dtype=float)


@dataclass(frozen=True)
class Resolution:
    phrase: str
    contact: tuple = None   # floor position when it can be driven to
    say: str = None         # what to report when it cannot


class TargetResolver:
    """Hold one operator target until it can be placed on the floor, up to `wait` seconds."""

    def __init__(self, wait=RESOLVE_WAIT):
        self.wait_ns = int(wait * 1e9)
        self.target = self.deadline_ns = None

    @property
    def busy(self):
        return self.target is not None

    def accept(self, target, now_ns):
        """Start on `target`. False (and nothing changes) if one is already being placed."""
        if self.busy:
            return False
        self.target, self.deadline_ns = target, now_ns + self.wait_ns
        return True

    def poll(self, now_ns, poses, calibration, robot_pose, arena):
        """None while waiting; a Resolution once the target is placed or has failed.

        `calibration` is (image_size, intrinsics, distortion) or None before the first camera
        info; `robot_pose` is (x, y, yaw) or None unless the robot state is fresh.
        """
        target = self.target
        if target is None:
            return None
        optical = poses.nearest(target.stamp_ns)
        if optical is not None and calibration is not None and robot_pose is not None:
            self.target = None
            image_size, intrinsics, distortion = calibration
            try:
                estimate = locate_box(target.box, image_size, optical, intrinsics, distortion, arena)
            except ValueError:
                estimate = TargetEstimate('unsafe_contact')
            if estimate.status != 'located':
                return Resolution(target.phrase,
                                  say=f'I could not place the {target.phrase} on the floor.')
            if not reachable_contact(estimate, robot_pose, arena):
                return Resolution(target.phrase, say=f'I found the {target.phrase}, '
                                  'but there is no safe approach point.')
            return Resolution(target.phrase, contact=estimate.contact)
        if now_ns < self.deadline_ns:
            return None
        self.target = None
        if optical is None:
            say = f'I could not tell where the camera was looking when it saw the {target.phrase}.'
        else:
            say = f'I saw the {target.phrase}, but my camera or position was not up to date.'
        return Resolution(target.phrase, say=say)
