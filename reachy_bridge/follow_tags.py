"""Make the Reachy Mini's head follow ArUco tags (the ones stuck on the TurtleBot).

Runs ON the Reachy (Raspberry Pi), in the SDK's environment, next to bridge.py:

    /venvs/apps_venv/bin/python follow_tags.py --dry-run          # look only: no motor commands
    /venvs/apps_venv/bin/python follow_tags.py                    # follow any tag
    /venvs/apps_venv/bin/python follow_tags.py --ids 0 1 2 3 4 --duration 60

Stop bridge.py first: both want the camera and the head. Ctrl-C (or SIGTERM, or --duration
running out) sends the head (and the body) back to where they started and then disables the
motors.

Self-contained on purpose: the robot does not have the eye_perception package, so the small
OpenCV 4.5 / 4.7+ ArUco compatibility code from tag_detector.py is copied in below. The SDK
is imported only when the robot is opened, so the maths and detection import (and are tested)
on a laptop with no SDK.

Frames and signs (base frame: x forward, y left, z up)
  - yaw is rotation about z, positive turns LEFT; pitch is positive when the head looks DOWN.
    head rotation = Rz(yaw) @ Ry(pitch), roll 0.
  - image: u right, v down, principal point at the image centre, focal length from --hfov.
  - a tag right of centre means turn right (yaw decreases); below centre means look down
    (pitch increases). The tag's angular offset in the image (target - measured) is the error.

How it moves: a thread grabs frames (~30 fps) and detects tags; a 50 Hz loop keeps an absolute
pan angle (base frame) and a pitch as its goal. The loop samples the measured head pose every
tick into a short history; each frame is matched with the pose at its exposure (arrival time
minus --latency), because the camera and the motors both lag. The tag's absolute direction is
that pose plus the tag's offset in the image, independent of how far the command has moved
since. A detection outside the deadband moves the goal --smooth of the way to that direction
plus a bias, a slow integral of the offset (--bias-gain, limited to --bias-limit) that cancels a
steady command-versus-actual mismatch (the head sags, and its reachable yaw shrinks as pitch
grows). The head yaw command is the pan, rate-limited; the body command follows the pan at
--max-body-speed, and the head yaw stays within --yaw-limit of the body command. --no-body
keeps the body still (body_yaw=None on every call). If the tag is lost it holds for --hold
seconds, then sweeps slowly around the last-seen pan (and the bias is reset).

--dry-run note: with no motion the image error never shrinks, so the printed goal keeps
moving toward the limits while the tag is in view. Use it to check visibility, not to tune.
"""
import argparse
import bisect
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

LOOP_HZ = 50.0
STATUS_HZ = 2.0
BIAS_WINDOW = math.radians(20.0)  # bias integrates only offsets smaller than this
TRACK_TIMEOUT = 0.2          # s without a tagged frame before "tracking" becomes "holding"
SWEEP_AMPLITUDE_DEG = 35.0
SWEEP_PERIOD_S = 8.0
ROI_MIN_PX = 160             # smallest crop side for ROI tracking
MAX_DT = 0.1                 # s; longer gaps (a stalled loop) are not integrated in one step
NEUTRAL_TRANSLATION = (0.0, 0.0, 0.0)   # reachy_mini.INIT_HEAD_POSE is np.eye(4) (SDK 1.3.0)


# ---------------------------------------------------------------- pure maths

def focal_length_px(width, hfov_deg):
    """Focal length in pixels for an image `width` px wide with horizontal field of view hfov_deg."""
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def pixel_offset_angles(u, v, cx, cy, f):
    """(right, down) angles in rad from the image centre to pixel (u, v); right/down positive."""
    return math.atan((u - cx) / f), math.atan((v - cy) / f)


def target_angles(u, v, width, height, hfov_deg, measured_yaw, measured_pitch):
    """Head (yaw, pitch) in rad that would put pixel (u, v) at the image centre.

    measured_* is the head pose read when the frame arrived. Right of centre -> yaw decreases
    (turn right); below centre -> pitch increases (look down). Also returns the angular image
    error in rad, hypot(right, down).
    """
    f = focal_length_px(width, hfov_deg)
    right, down = pixel_offset_angles(u, v, width / 2.0, height / 2.0, f)
    return measured_yaw - right, measured_pitch + down, math.hypot(right, down)


def head_pose(yaw, pitch, translation=NEUTRAL_TRANSLATION):
    """4x4 head pose in the base frame: rotation Rz(yaw) @ Ry(pitch), fixed translation, roll 0."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    pose = np.eye(4)
    pose[:3, :3] = rz @ ry
    pose[:3, 3] = translation
    return pose


def pose_yaw_pitch(pose):
    """(yaw, pitch) in rad of a 4x4 head pose (inverse of head_pose for roll 0)."""
    R = np.asarray(pose, dtype=float)[:3, :3]
    return float(math.atan2(R[1, 0], R[0, 0])), float(math.asin(max(-1.0, min(1.0, -R[2, 0]))))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def track_update(goal, bias, target, offset, smooth, deadband, bias_gain, bias_limit):
    """One detection's update of an axis: returns (goal, bias).

    target  absolute angle where the tag is: the head pose at the frame's exposure + offset
    offset  the tag's angular offset in the image (target - pose at exposure)
    bias    slow integral of the offset that cancels a steady command-vs-actual mismatch

    The bias integrates on every detection: bias += bias_gain * offset, clamped to +-bias_limit.
    Outside the deadband (|offset| > deadband) the goal moves smooth of the way to target + bias.
    Inside it the goal only absorbs the bias change, so the integrator keeps acting on a small
    steady error instead of winding up unseen behind the deadband.
    """
    # Only integrate near-centred errors: big offsets during a fast move or a reacquisition
    # are lag, not mismatch, and would wind the bias up into an overshoot.
    new_bias = bias
    if abs(offset) <= BIAS_WINDOW:
        new_bias = clamp(bias + bias_gain * offset, -bias_limit, bias_limit)
    if abs(offset) <= deadband:
        return goal + (new_bias - bias), new_bias
    return goal + smooth * ((target + new_bias) - goal), new_bias


class PoseHistory:
    """Thread-safe ring buffer of measured head poses: (time, yaw, pitch), about `span` s long."""

    def __init__(self, span=1.0):
        self.span = span
        self._lock = threading.Lock()
        self._t, self._yaw, self._pitch = [], [], []

    def add(self, t, yaw, pitch):
        with self._lock:
            self._t.append(t)
            self._yaw.append(yaw)
            self._pitch.append(pitch)
            n = bisect.bisect_left(self._t, t - self.span)
            if n:
                del self._t[:n], self._yaw[:n], self._pitch[:n]

    def at(self, t):
        """(yaw, pitch) at time t, linearly interpolated; the newest sample if t is newer than
        every sample or older than the buffer reaches; None if the buffer is empty."""
        with self._lock:
            if not self._t:
                return None
            i = bisect.bisect_right(self._t, t)
            if i == 0 or i == len(self._t):
                return self._yaw[-1], self._pitch[-1]
            t0, t1 = self._t[i - 1], self._t[i]
            w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return (self._yaw[i - 1] + w * (self._yaw[i] - self._yaw[i - 1]),
                    self._pitch[i - 1] + w * (self._pitch[i] - self._pitch[i - 1]))

    def newest(self):
        with self._lock:
            return (self._yaw[-1], self._pitch[-1]) if self._t else None


def rate_limit_step(current, goal, max_speed, dt):
    """Move current toward goal by at most max_speed * dt."""
    step = max_speed * dt
    return current + clamp(goal - current, -step, step)


def limit_command(yaw, pitch, body_yaw, yaw_limit, pitch_min, pitch_max):
    """Clamp head yaw to body_yaw +- yaw_limit and pitch to [pitch_min, pitch_max]."""
    return (clamp(yaw, body_yaw - yaw_limit, body_yaw + yaw_limit),
            clamp(pitch, pitch_min, pitch_max))


def pan_range(start_body, pan_limit, yaw_limit, follow_body=True):
    """(lo, hi) allowed for the pan angle and the body command, in the base frame.

    start_body +- pan_limit when the body follows, start_body +- yaw_limit when it stays put.
    """
    half = pan_limit if follow_body else yaw_limit
    return start_body - half, start_body + half


def sweep_yaw(center, t, amplitude, period, lo, hi):
    """Search yaw at t seconds into the sweep: center + amplitude * sin(2 pi t / period), clamped."""
    return clamp(center + amplitude * math.sin(2.0 * math.pi * t / period), lo, hi)


def lost_state(age, hold):
    """('tracking' | 'holding' | 'searching', seconds into the sweep) for a tag last seen age s ago."""
    if age <= TRACK_TIMEOUT:
        return 'tracking', 0.0
    if age < hold:
        return 'holding', 0.0
    return 'searching', age - max(hold, TRACK_TIMEOUT)


# ---------------------------------------------------------------- detection

def get_dictionary(name):
    """'DICT_5X5_250' -> the OpenCV dictionary. Raises ValueError on an unknown name."""
    code = getattr(cv2.aruco, name, None)
    if not name.startswith('DICT_') or not isinstance(code, int):
        options = ', '.join(n for n in dir(cv2.aruco) if n.startswith('DICT_'))
        raise ValueError(f'unknown ArUco dictionary {name!r}; options: {options}')
    return cv2.aruco.getPredefinedDictionary(code)


def _parameters():
    if hasattr(cv2.aruco, 'DetectorParameters_create'):          # OpenCV < 4.7
        return cv2.aruco.DetectorParameters_create()
    return cv2.aruco.DetectorParameters()


class TagDetector:
    """Finds tags of one dictionary. Works with OpenCV 4.5/4.6 (detectMarkers) and 4.7+ (ArucoDetector)."""

    def __init__(self, dictionary='DICT_5X5_250'):
        self.dictionary = get_dictionary(dictionary)
        self.params = _parameters()
        if hasattr(cv2.aruco, 'ArucoDetector'):
            self._detector = cv2.aruco.ArucoDetector(self.dictionary, self.params)
        else:
            self._detector = None

    def detect(self, image):
        """{id: (4, 2) float corners} for every tag seen (the bigger one if an id repeats)."""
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
            if i not in found or _area(c) > _area(found[i]):
                found[i] = c
        return found


def _area(corners):
    x, y = corners[:, 0], corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def target_point(found, wanted_ids=None):
    """(u, v, sorted ids) = mean of the centres of the wanted tags in `found`, or None if none.

    wanted_ids None means any id.
    """
    ids = sorted(i for i in found if wanted_ids is None or i in wanted_ids)
    if not ids:
        return None
    centres = np.array([np.asarray(found[i], dtype=float).reshape(4, 2).mean(axis=0) for i in ids])
    u, v = centres.mean(axis=0)
    return float(u), float(v), tuple(ids)


def to_gray(frame):
    """Grey image from a BGR frame (or the frame itself if it already is grey). Do once per frame."""
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def tag_side(found, wanted_ids=None):
    """Longest edge in pixels over the wanted tags in `found` (0.0 if there are none)."""
    sides = [0.0]
    for i, c in found.items():
        if wanted_ids is None or i in wanted_ids:
            c = np.asarray(c, dtype=float).reshape(4, 2)
            sides.append(float(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).max()))
    return max(sides)


def roi_box(last_uv, side, width, height, roi_scale, min_size=ROI_MIN_PX):
    """(x0, y0, x1, y1) integer pixel box for the next crop: a square of roi_scale * side px
    (at least min_size) centred on last_uv, moved to stay inside the image (and shrunk to the
    shorter image side if it is bigger than that)."""
    size = int(round(max(min_size, roi_scale * side)))
    size = min(size, width, height)
    x0 = int(clamp(round(last_uv[0] - size / 2.0), 0, width - size))
    y0 = int(clamp(round(last_uv[1] - size / 2.0), 0, height - size))
    return x0, y0, x0 + size, y0 + size


def _shift(found, dx, dy, scale=1.0):
    """Corners from crop/downscaled coordinates back to full-image pixels.

    A downscaled pixel centre (x + 0.5) / scale - 0.5 is where it lies in the full image."""
    out = {}
    for i, c in found.items():
        c = np.asarray(c, dtype=float)
        out[i] = ((c + 0.5) / scale - 0.5 + [dx, dy]) if scale != 1.0 else c + [dx, dy]
    return out


def detect_full(detector, gray, scale):
    """Detect on the whole grey frame shrunk by `scale` (0 < scale <= 1); corners in full-res pixels."""
    if scale >= 1.0:
        return detector.detect(gray)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return _shift(detector.detect(small), 0, 0, scale)


def detect_tracked(detector, gray, wanted_ids, last, detect_scale, roi_scale):
    """Find tags, trying a full-resolution crop around the last sighting first.

    last  (u, v, side) of the wanted tags in the previous frame, or None if none were seen.
    Returns (found, mode): corners in full-image pixels and 'roi' or 'full'. 'roi' only if the
    crop contained a wanted tag; otherwise (or with last None, or roi_scale 0) the whole frame
    is searched at detect_scale and the mode is 'full'.
    """
    if last is not None and roi_scale > 0:
        h, w = gray.shape[:2]
        x0, y0, x1, y1 = roi_box(last[:2], last[2], w, h, roi_scale)
        crop = np.ascontiguousarray(gray[y0:y1, x0:x1])
        found = _shift(detector.detect(crop), x0, y0)
        if target_point(found, wanted_ids) is not None:
            return found, 'roi'
    return detect_full(detector, gray, detect_scale), 'full'


# ---------------------------------------------------------------- camera thread

@dataclass(frozen=True)
class Detection:
    seq: int            # frame number, to tell a new detection from the one already used
    stamp: float        # time.monotonic() when the frame arrived
    offset_yaw: float   # tag's angular offset in the image (rad): target yaw - pose at exposure
    offset_pitch: float
    measured_yaw: float     # head pose at the frame's exposure (arrival time - latency)
    measured_pitch: float
    error: float        # angular image error (rad)
    ids: tuple
    mode: str = 'full'  # 'roi' (crop around the last sighting) or 'full' (downscaled whole frame)

    @property
    def target_yaw(self):
        return self.measured_yaw + self.offset_yaw

    @property
    def target_pitch(self):
        return self.measured_pitch + self.offset_pitch


@dataclass(frozen=True)
class Snapshot:
    frames: int             # frames processed so far
    frame_ids: tuple        # tag ids in the latest frame (all tags, or the wanted ones if any)
    detection: object       # newest Detection (a frame with wanted tags), or None
    detect_time: float = 0.0    # seconds spent detecting, summed over all frames
    mode: str = '-'         # 'roi' or 'full' for the latest frame ('-' before the first)


class FrameWorker(threading.Thread):
    """Grabs frames, detects tags, and publishes the newest result for the control loop.

    pose_at(t) gives the measured head (yaw, pitch) at monotonic time t (or None); each frame is
    matched with the pose at its arrival time minus `latency`, the camera-plus-driver delay.
    """

    def __init__(self, get_frame, pose_at, detector, wanted_ids, hfov_deg, latency=0.10,
                 detect_scale=0.5, roi_scale=4.0):
        super().__init__(name='frame-worker', daemon=True)
        self.get_frame = get_frame
        self.pose_at = pose_at
        self.detector = detector
        self.wanted_ids = None if wanted_ids is None else set(wanted_ids)
        self.hfov_deg = hfov_deg
        self.latency = latency
        self.detect_scale = detect_scale
        self.roi_scale = roi_scale
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frames = 0
        self._frame_ids = ()
        self._detection = None
        self._detect_time = 0.0
        self._mode = '-'
        self.error = None

    def snapshot(self):
        with self._lock:
            return Snapshot(self._frames, self._frame_ids, self._detection,
                            self._detect_time, self._mode)

    def run(self):
        last = None             # (u, v, side) of the wanted tags in the previous frame
        try:
            while not self.stop_event.is_set():
                frame = self.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue
                stamp = time.monotonic()
                pose = self.pose_at(stamp - self.latency)       # where the head was at exposure
                if pose is None:
                    continue
                measured_yaw, measured_pitch = pose
                h, w = frame.shape[:2]
                t0 = time.perf_counter()
                found, mode = detect_tracked(self.detector, to_gray(frame), self.wanted_ids, last,
                                             self.detect_scale, self.roi_scale)
                spent = time.perf_counter() - t0
                hit = target_point(found, self.wanted_ids)
                last = (hit[0], hit[1], tag_side(found, self.wanted_ids)) if hit else None
                with self._lock:
                    self._frames += 1
                    self._detect_time += spent
                    self._mode = mode
                    self._frame_ids = hit[2] if hit else tuple(sorted(found))
                    if hit:
                        u, v, ids = hit
                        yaw, pitch, err = target_angles(u, v, w, h, self.hfov_deg,
                                                        measured_yaw, measured_pitch)
                        self._detection = Detection(self._frames, stamp, yaw - measured_yaw,
                                                    pitch - measured_pitch, measured_yaw,
                                                    measured_pitch, err, ids, mode)
        except Exception as exc:    # noqa: BLE001  reported by the main loop
            self.error = exc
            self.stop_event.set()


# ---------------------------------------------------------------- control

def status_line(fps, ids, error, measured, goal, command, body, origin, state, dry_run,
                detect_ms=0.0, mode='-', bias=(0.0, 0.0)):
    """One status line. Yaw values (and body) are relative to `origin`, the start body yaw.

    measured, goal, command and bias are (yaw, pitch) in rad; measured may be None before the
    first pose sample. The bias is an offset, so it is printed as is.
    """
    deg = math.degrees
    err = '  -  ' if error is None else f'{deg(error):5.1f}'
    seen = ','.join(str(i) for i in ids) if ids else '-'
    meas = '   -      -' if measured is None else f'{deg(measured[0] - origin):6.1f} {deg(measured[1]):5.1f}'
    return (f"{'[dry-run] ' if dry_run else ''}fps {fps:4.1f} det {detect_ms:4.0f}ms {mode:<4}  ids {seen:<9} err {err} deg | "
            f"yaw rel start body, pitch abs, deg | meas {meas}  "
            f"goal {deg(goal[0] - origin):6.1f} {deg(goal[1]):5.1f}  "
            f"cmd {deg(command[0] - origin):6.1f} {deg(command[1]):5.1f}  "
            f"body {deg(body - origin):6.1f}  bias {deg(bias[0]):5.1f} {deg(bias[1]):5.1f} | {state}")


def follow(mini, args, stop):
    """Run the tracking loop on an open robot until `stop` is set or --duration passes."""
    dry = args.dry_run
    body_on = not args.no_body
    start_pose = np.array(mini.get_current_head_pose(), dtype=float, copy=True)
    start_body = float(mini.get_current_joint_positions()[0][0])
    yaw_limit = math.radians(args.yaw_limit)
    pan_lo, pan_hi = pan_range(start_body, math.radians(args.pan_limit), yaw_limit, body_on)
    pitch_min, pitch_max = math.radians(args.pitch_min), math.radians(args.pitch_max)
    max_yaw_speed, max_pitch_speed = math.radians(args.max_yaw_speed), math.radians(args.max_pitch_speed)
    max_body_speed = math.radians(args.max_body_speed)
    deadband, smooth = math.radians(args.deadband), args.smooth
    bias_gain, bias_limit = args.bias_gain, math.radians(args.bias_limit)
    amplitude = math.radians(SWEEP_AMPLITUDE_DEG)
    start_yaw, start_pitch = pose_yaw_pitch(start_pose)
    print(f'start head yaw {math.degrees(start_yaw):.1f} pitch {math.degrees(start_pitch):.1f} deg, '
          f'body yaw {math.degrees(start_body):.1f} deg'
          + ('  [dry-run: no motor commands]' if dry else '')
          + ('  [head only: body stays put]' if not body_on else ''))

    neutral_pitch = clamp(math.radians(args.start_pitch), pitch_min, pitch_max)
    history = PoseHistory()
    worker = None
    try:
        if not dry:
            mini.enable_motors()
            mini.goto_target(head=head_pose(start_body, neutral_pitch), duration=2.0, body_yaw=None)

        detector = TagDetector(args.dict)
        history.add(time.monotonic(), *pose_yaw_pitch(mini.get_current_head_pose()))
        worker = FrameWorker(mini.media.get_frame, history.at, detector, args.ids, args.hfov,
                             args.latency, args.detect_scale, args.roi_scale)
        worker.start()

        goal = [start_body, neutral_pitch]          # absolute pan (base frame), pitch
        pan_cmd, pitch_cmd = start_body, neutral_pitch
        body_cmd = start_body
        bias = [0.0, 0.0]               # per-axis integral of the image offset
        t_start = last = next_tick = time.monotonic()
        last_seen = t_start             # nothing seen yet: hold from now, then search
        seen_ever = False
        last_seq = 0
        sweep_center = goal[0]
        last_error = None
        last_status = t_start
        status_frames, status_dtime = 0, 0.0
        while not stop.is_set() and not worker.stop_event.is_set():
            now = time.monotonic()
            if args.duration > 0 and now - t_start >= args.duration:
                break
            dt = min(now - last, MAX_DT)
            last = now

            history.add(now, *pose_yaw_pitch(mini.get_current_head_pose()))
            measured = history.newest()
            snap = worker.snapshot()
            det = snap.detection
            if det is not None and det.seq != last_seq:
                last_seq = det.seq
                last_seen = det.stamp
                seen_ever = True
                last_error = det.error
                if all(math.isfinite(x) for x in (det.offset_yaw, det.offset_pitch)):
                    goal[0], bias[0] = track_update(goal[0], bias[0], det.target_yaw, det.offset_yaw,
                                                    smooth, deadband, bias_gain, bias_limit)
                    goal[1], bias[1] = track_update(goal[1], bias[1], det.target_pitch,
                                                    det.offset_pitch, smooth, deadband,
                                                    bias_gain, bias_limit)
                    goal[0] = clamp(goal[0], pan_lo, pan_hi)
                    goal[1] = clamp(goal[1], pitch_min, pitch_max)
                    sweep_center = goal[0]

            state, sweep_t = lost_state(now - last_seen, args.hold)
            if state == 'tracking' and not seen_ever:
                state = 'holding'
            if state != 'tracking':
                last_error = None
            if state == 'searching':
                bias[0] = bias[1] = 0.0
                goal[0] = sweep_yaw(sweep_center, sweep_t, amplitude, SWEEP_PERIOD_S, pan_lo, pan_hi)

            pan_cmd = clamp(rate_limit_step(pan_cmd, goal[0], max_yaw_speed, dt), pan_lo, pan_hi)
            pitch_cmd = clamp(rate_limit_step(pitch_cmd, goal[1], max_pitch_speed, dt),
                              pitch_min, pitch_max)
            if body_on:
                body_cmd = clamp(rate_limit_step(body_cmd, pan_cmd, max_body_speed, dt), pan_lo, pan_hi)
            head_yaw, pitch_cmd = limit_command(pan_cmd, pitch_cmd, body_cmd, yaw_limit,
                                                pitch_min, pitch_max)
            if not dry:
                mini.set_target(head=head_pose(head_yaw, pitch_cmd),
                                body_yaw=float(body_cmd) if body_on else None)

            if now - last_status >= 1.0 / STATUS_HZ:
                n = snap.frames - status_frames
                fps = n / (now - last_status)
                detect_ms = 1000.0 * (snap.detect_time - status_dtime) / n if n else 0.0
                print(status_line(fps, snap.frame_ids, last_error, measured, goal,
                                  (head_yaw, pitch_cmd), body_cmd, start_body, state, dry,
                                  detect_ms, snap.mode, bias), flush=True)
                last_status, status_frames, status_dtime = now, snap.frames, snap.detect_time

            next_tick += 1.0 / LOOP_HZ
            time.sleep(max(0.0, next_tick - time.monotonic()))
            if next_tick < time.monotonic() - MAX_DT:       # fell behind: do not burst to catch up
                next_tick = time.monotonic()
        if worker.error is not None:
            raise RuntimeError(f'camera thread failed: {worker.error!r}') from worker.error
    finally:
        if worker is not None:
            worker.stop_event.set()
            worker.join(timeout=1.0)
        if not dry:
            try:
                mini.goto_target(head=start_pose, duration=3.0,
                                 body_yaw=start_body if body_on else None)
            finally:
                mini.disable_motors()


# ---------------------------------------------------------------- command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--dict', default='DICT_5X5_250', help='ArUco dictionary (default: DICT_5X5_250)')
    p.add_argument('--ids', type=int, nargs='+', default=None, metavar='ID',
                   help='tag ids to follow, e.g. --ids 0 1 2 3 4 (default: any id)')
    p.add_argument('--hfov', type=float, default=75.0,
                   help='camera horizontal field of view in degrees (default: 75)')
    p.add_argument('--start-pitch', type=float, default=20.0,
                   help='neutral pitch in degrees, positive looks down (default: 20)')
    p.add_argument('--smooth', type=float, default=0.5,
                   help='fraction of the way the goal moves toward each new detection (default: 0.5)')
    p.add_argument('--latency', type=float, default=0.10,
                   help='camera + driver delay in seconds: a frame is matched with the head pose '
                        'this long before it arrived (default: 0.10)')
    p.add_argument('--bias-gain', type=float, default=0.03,
                   help='per-detection gain of the integral that cancels a steady command-vs-actual '
                        'mismatch; 0 turns it off (default: 0.03)')
    p.add_argument('--bias-limit', type=float, default=15.0,
                   help='bias is clamped to +- this, degrees (default: 15)')
    p.add_argument('--deadband', type=float, default=2.0,
                   help='ignore image errors smaller than this, degrees (default: 2)')
    p.add_argument('--max-yaw-speed', type=float, default=150.0,
                   help='head pan speed limit, deg/s (default: 150)')
    p.add_argument('--max-pitch-speed', type=float, default=100.0, help='deg/s (default: 100)')
    p.add_argument('--max-body-speed', type=float, default=90.0,
                   help='body follow speed limit, deg/s (default: 90)')
    p.add_argument('--yaw-limit', type=float, default=25.0,
                   help='head yaw stays within the body command +- this, degrees (default: 25)')
    p.add_argument('--pan-limit', type=float, default=90.0,
                   help='pan and body stay within the start body yaw +- this, degrees (default: 90)')
    p.add_argument('--no-body', action='store_true',
                   help='head only: never command the body (body_yaw=None), pan limited to '
                        'start body yaw +- --yaw-limit')
    p.add_argument('--pitch-min', type=float, default=-20.0, help='degrees (default: -20)')
    p.add_argument('--pitch-max', type=float, default=40.0, help='degrees (default: 40)')
    p.add_argument('--hold', type=float, default=1.0,
                   help='seconds to hold still after losing the tag before sweeping (default: 1)')
    p.add_argument('--roi-scale', type=float, default=4.0,
                   help='after a sighting, search a full-resolution square this many tag sides '
                        'wide around it first (min 160 px); 0 turns this off (default: 4)')
    p.add_argument('--detect-scale', type=float, default=0.5,
                   help='shrink factor for whole-frame detection, 0 < s <= 1 (default: 0.5)')
    p.add_argument('--duration', type=float, default=0.0,
                   help='stop after this many seconds, 0 = run until Ctrl-C (default: 0)')
    p.add_argument('--dry-run', action='store_true',
                   help='send no motor commands (no enable, no set_target); only detect and print')
    p.add_argument('--reachy-ip', default=None,
                   help="robot's IP when running off the robot (default: the local daemon)")
    args = p.parse_args(argv)
    if not 0.0 < args.smooth <= 1.0:
        p.error('--smooth must be in (0, 1]')
    if not 0.0 < args.hfov < 180.0:
        p.error('--hfov must be in (0, 180)')
    if args.pitch_min >= args.pitch_max:
        p.error('--pitch-min must be below --pitch-max')
    if not 0.0 < args.detect_scale <= 1.0:
        p.error('--detect-scale must be in (0, 1]')
    if min(args.latency, args.bias_gain, args.bias_limit, args.deadband, args.hold, args.duration, args.yaw_limit, args.pan_limit, args.roi_scale,
           args.max_yaw_speed, args.max_pitch_speed, args.max_body_speed) < 0:
        p.error('deadband, hold, duration, roi-scale, limits and speeds must not be negative')
    try:
        get_dictionary(args.dict)
    except ValueError as err:
        p.error(str(err))
    return args


def main(argv=None):
    args = parse_args(argv)
    stop = threading.Event()

    def request_stop(signum, frame):        # noqa: ARG001
        stop.set()
    signal.signal(signal.SIGTERM, request_stop)

    import bridge       # here, not at the top: it imports the SDK, which a laptop lacks
    print(f'connecting to Reachy at {args.reachy_ip or "(local daemon)"}')
    try:
        with bridge.connect(args.reachy_ip, automatic_body_yaw=False) as mini:
            follow(mini, args, stop)
    except KeyboardInterrupt:
        pass
    print('stopped')
    return 0


if __name__ == '__main__':
    sys.exit(main())
