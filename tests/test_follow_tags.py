"""Offline tests for reachy_bridge/follow_tags.py: the maths, the detection and the control loop
with a fake robot. Nothing here needs the Reachy SDK or hardware."""
import argparse
import math
import threading
import time

import numpy as np
import pytest

import follow_tags as ft

cv2 = pytest.importorskip('cv2')

W, H = 1280, 720
D = math.radians


def marker_image(marker_id, centre, size=120, dictionary='DICT_5X5_250'):
    """White W x H BGR image with one marker whose centre is at `centre` (u, v)."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    if hasattr(cv2.aruco, 'generateImageMarker'):
        tag = cv2.aruco.generateImageMarker(d, marker_id, size)
    else:
        tag = cv2.aruco.drawMarker(d, marker_id, size)
    img = np.full((H, W), 255, np.uint8)
    u0, v0 = int(round(centre[0] - size / 2)), int(round(centre[1] - size / 2))
    img[v0:v0 + size, u0:u0 + size] = tag
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- maths

def test_focal_length_from_hfov():
    f = ft.focal_length_px(1280, 75.0)
    assert f == pytest.approx(640 / math.tan(D(37.5)))
    # a point at the image edge is hfov / 2 off the axis
    assert math.atan(640 / f) == pytest.approx(D(37.5))


def test_tag_at_centre_leaves_pose_unchanged():
    yaw, pitch, err = ft.target_angles(640, 360, W, H, 75, D(5), D(10))
    assert (yaw, pitch, err) == pytest.approx((D(5), D(10), 0.0))


def test_tag_right_of_centre_decreases_yaw():
    yaw, pitch, err = ft.target_angles(640 + 200, 360, W, H, 75, D(5), D(10))
    f = ft.focal_length_px(W, 75)
    assert yaw == pytest.approx(D(5) - math.atan(200 / f))
    assert yaw < D(5)
    assert pitch == pytest.approx(D(10))
    assert err == pytest.approx(math.atan(200 / f))


def test_tag_left_of_centre_increases_yaw():
    yaw, _, _ = ft.target_angles(640 - 200, 360, W, H, 75, 0.0, 0.0)
    assert yaw > 0


def test_tag_below_centre_increases_pitch():
    yaw, pitch, _ = ft.target_angles(640, 360 + 100, W, H, 75, D(5), D(10))
    f = ft.focal_length_px(W, 75)
    assert pitch == pytest.approx(D(10) + math.atan(100 / f))
    assert pitch > D(10)
    assert yaw == pytest.approx(D(5))


def test_tag_above_centre_decreases_pitch():
    _, pitch, _ = ft.target_angles(640, 360 - 100, W, H, 75, 0.0, D(10))
    assert pitch < D(10)


def test_image_edge_is_half_hfov():
    yaw, _, err = ft.target_angles(W, 360, W, H, 75, 0.0, 0.0)
    assert yaw == pytest.approx(-D(37.5))
    assert err == pytest.approx(D(37.5))


def test_pose_build_and_decompose_round_trip():
    for yaw_deg in (-40, -5, 0, 12, 40):
        for pitch_deg in (-20, 0, 10, 25):
            pose = ft.head_pose(D(yaw_deg), D(pitch_deg))
            y, p = ft.pose_yaw_pitch(pose)
            assert (y, p) == pytest.approx((D(yaw_deg), D(pitch_deg)))


def test_pose_axes_and_signs():
    # positive yaw turns the forward axis to the left (+y); positive pitch tips it down (-z)
    left = ft.head_pose(D(30), 0.0)[:3, 0]
    assert left == pytest.approx([math.cos(D(30)), math.sin(D(30)), 0.0])
    down = ft.head_pose(0.0, D(30))[:3, 0]
    assert down == pytest.approx([math.cos(D(30)), 0.0, -math.sin(D(30))])


def test_pose_is_rigid_with_fixed_translation_and_no_roll():
    pose = ft.head_pose(D(20), D(-10), translation=(0.01, 0.02, 0.03))
    R = pose[:3, :3]
    assert R @ R.T == pytest.approx(np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert pose[:3, 3] == pytest.approx([0.01, 0.02, 0.03])
    assert pose[3] == pytest.approx([0, 0, 0, 1])
    # roll 0: the left axis (second column) stays horizontal
    assert R[2, 1] == pytest.approx(0.0)
    assert ft.head_pose(0.1, 0.2)[:3, 3] == pytest.approx(ft.NEUTRAL_TRANSLATION)


def test_decompose_ignores_translation_and_clips_rounding():
    pose = np.eye(4)
    pose[2, 0] = -1.0000000001
    assert ft.pose_yaw_pitch(pose)[1] == pytest.approx(math.pi / 2)


def update(goal, bias, target, offset, smooth=0.5, deadband=D(2), gain=0.0, limit=D(15)):
    return ft.track_update(goal, bias, target, offset, smooth, deadband, gain, limit)


def test_track_update_moves_goal_toward_absolute_target():
    # no bias: the goal covers `smooth` of the way to the tag's absolute direction
    assert update(0.0, 0.0, D(10), D(10)) == pytest.approx((D(5), 0.0))
    assert update(D(5), 0.0, D(10), D(10)) == pytest.approx((D(7.5), 0.0))
    assert update(0.0, 0.0, -D(10), -D(10), smooth=1.0) == pytest.approx((-D(10), 0.0))


def test_track_update_target_includes_the_bias():
    goal, bias = update(0.0, D(4), D(10), D(10), smooth=1.0, gain=0.03)
    assert bias == pytest.approx(D(4) + 0.03 * D(10))
    assert goal == pytest.approx(D(10) + bias)


def test_track_update_deadband_is_on_the_image_offset():
    assert update(D(1), 0.0, D(2.9), D(1.9))[0] == D(1)               # offset inside: ignored
    assert update(D(1), 0.0, D(2.9), -D(2.0))[0] == D(1)              # exactly the deadband: ignored
    assert update(0.0, 0.0, D(3.1), D(2.1))[0] != 0.0                 # just outside: moves
    # a centred tag never moves the goal, however far goal and target are apart
    assert update(D(20), 0.0, D(5), 0.0) == (D(20), 0.0)


def test_bias_integrates_on_every_detection_and_goal_absorbs_it_inside_the_deadband():
    goal, bias = update(D(8), 0.0, D(9.5), D(1.5), gain=0.1)           # inside the deadband
    assert bias == pytest.approx(D(0.15))
    assert goal == pytest.approx(D(8) + D(0.15))                       # no windup behind the deadband
    for _ in range(5):                                                 # and again: keeps integrating
        goal, bias = update(goal, bias, D(9.5), D(1.5), gain=0.1)
    assert bias == pytest.approx(D(0.9))
    assert goal == pytest.approx(D(8) + D(0.9))


def test_bias_is_clamped_in_both_directions():
    bias = 0.0
    for _ in range(1000):
        _, bias = update(0.0, bias, D(18), D(18), gain=0.03, limit=D(15))
    assert bias == pytest.approx(D(15))
    for _ in range(2000):
        _, bias = update(0.0, bias, -D(18), -D(18), gain=0.03, limit=D(15))
    assert bias == pytest.approx(-D(15))
    # offsets outside BIAS_WINDOW are lag, not mismatch: the bias ignores them
    assert update(0.0, D(2), D(30), D(30), gain=0.03, limit=D(15))[1] == pytest.approx(D(2))
    # a saturated bias does not move the goal when the offset is inside the deadband
    assert update(D(3), D(15), 0.0, D(1), gain=0.03, limit=D(15))[0] == pytest.approx(D(3))


def test_pose_history_interpolates_linearly():
    h = ft.PoseHistory()
    assert h.at(1.0) is None and h.newest() is None
    h.add(10.0, 0.0, D(10))
    h.add(10.1, D(10), D(20))
    h.add(10.3, D(30), D(40))
    assert h.at(10.0) == pytest.approx((0.0, D(10)))
    assert h.at(10.05) == pytest.approx((D(5), D(15)))
    assert h.at(10.1) == pytest.approx((D(10), D(20)))
    assert h.at(10.2) == pytest.approx((D(20), D(30)))
    assert h.newest() == pytest.approx((D(30), D(40)))


def test_pose_history_falls_back_to_the_newest_sample():
    h = ft.PoseHistory()
    h.add(10.0, D(1), D(2))
    assert h.at(9.0) == (D(1), D(2))            # buffer does not reach back that far
    h.add(10.5, D(3), D(4))
    assert h.at(9.0) == (D(3), D(4))            # older than every sample: newest
    assert h.at(11.0) == (D(3), D(4))           # newer than every sample: newest


def test_pose_history_forgets_old_samples():
    h = ft.PoseHistory(span=1.0)
    for k in range(200):                         # 4 s at 50 Hz
        h.add(k * 0.02, k * 0.001, 0.0)
    assert len(h._t) <= 52
    assert h.at(3.0) == pytest.approx((150 * 0.001, 0.0))
    assert h.at(1.0) == h.newest()               # 3 s old: gone, falls back


def test_worker_matches_each_frame_with_the_pose_at_exposure():
    asked = []
    arrived = []

    def get_frame():
        arrived.append(time.monotonic())
        return marker_image(0, (900.0, 300.0))

    def pose_at(t):
        asked.append(t)
        worker.stop_event.set()
        return (D(7), D(12))

    worker = ft.FrameWorker(get_frame, pose_at, ft.TagDetector(), None, 75.0, latency=0.1)
    worker.start()
    worker.join(timeout=5)
    assert worker.error is None and len(asked) == 1
    assert arrived[0] - 0.1 <= asked[0] <= time.monotonic() - 0.1       # arrival time minus latency
    det = worker.snapshot().detection
    assert det.measured_yaw == D(7) and det.measured_pitch == D(12)
    assert det.target_yaw == pytest.approx(D(7) + det.offset_yaw) and det.offset_yaw < 0   # tag is right


def test_pan_range():
    assert ft.pan_range(D(10), D(90), D(25)) == pytest.approx((D(-80), D(100)))
    assert ft.pan_range(D(10), D(90), D(25), follow_body=False) == pytest.approx((D(-15), D(35)))


def test_rate_limit_step():
    assert ft.rate_limit_step(0.0, D(90), D(60), 0.02) == pytest.approx(D(1.2))
    assert ft.rate_limit_step(0.0, -D(90), D(60), 0.02) == pytest.approx(-D(1.2))
    assert ft.rate_limit_step(0.0, D(0.5), D(60), 0.02) == pytest.approx(D(0.5))    # arrives, no overshoot
    assert ft.rate_limit_step(D(1), D(1), D(60), 0.02) == D(1)
    x = 0.0
    for _ in range(50):                                   # 1 s at 50 Hz covers 60 deg
        x = ft.rate_limit_step(x, D(100), D(60), 0.02)
    assert x == pytest.approx(D(60))


def test_limit_command_clamps_yaw_around_body_and_pitch():
    body = D(10)
    assert ft.limit_command(D(100), 0.0, body, D(40), D(-20), D(25))[0] == pytest.approx(D(50))
    assert ft.limit_command(-D(100), 0.0, body, D(40), D(-20), D(25))[0] == pytest.approx(-D(30))
    assert ft.limit_command(D(20), 0.0, body, D(40), D(-20), D(25)) == pytest.approx((D(20), 0.0))
    assert ft.limit_command(0.0, D(90), body, D(40), D(-20), D(25))[1] == pytest.approx(D(25))
    assert ft.limit_command(0.0, -D(90), body, D(40), D(-20), D(25))[1] == pytest.approx(-D(20))


def test_sweep_stays_within_amplitude_and_limits():
    amp, period = D(35), 8.0
    ts = np.linspace(0, 2 * period, 400)
    ys = [ft.sweep_yaw(D(5), t, amp, period, D(-40), D(40)) for t in ts]
    assert min(ys) >= D(-30) - 1e-9 and max(ys) <= D(40) + 1e-9
    assert max(ys) == pytest.approx(D(40), abs=D(0.2))            # 5 + 35, at the limit
    assert ft.sweep_yaw(D(5), 0.0, amp, period, D(-40), D(40)) == pytest.approx(D(5))   # starts at last-seen yaw
    assert ft.sweep_yaw(D(5), period, amp, period, D(-40), D(40)) == pytest.approx(D(5))  # periodic
    assert ft.sweep_yaw(D(5), period / 4, amp, period, D(-40), D(40)) == pytest.approx(D(40))
    assert ft.sweep_yaw(D(5), 3 * period / 4, amp, period, D(-40), D(40)) == pytest.approx(D(-30))


def test_sweep_clamps_to_the_limits():
    # last seen near the edge: the sweep is clipped to body yaw +- limit
    ys = [ft.sweep_yaw(D(30), t, D(35), 8.0, D(-40), D(40)) for t in np.linspace(0, 8, 200)]
    assert max(ys) == pytest.approx(D(40))                        # clipped
    assert min(ys) == pytest.approx(-D(5), abs=D(0.2))


def test_lost_state_timeline():
    assert ft.lost_state(0.1, 2.0) == ('tracking', 0.0)
    assert ft.lost_state(1.0, 2.0) == ('holding', 0.0)
    state, t = ft.lost_state(2.0 + 3.0, 2.0)
    assert state == 'searching' and t == pytest.approx(3.0)
    assert ft.lost_state(2.0, 2.0)[0] == 'searching'
    assert ft.lost_state(0.6, 0.0) == ('searching', pytest.approx(0.4))       # no hold: search after the track window


def test_closed_loop_cancels_a_constant_command_to_actual_offset():
    """Actual head = command + 10 deg (no lag). The bias integrator still centres the tag."""
    mismatch, tag = D(10), D(-30)
    goal = command = bias = 0.0
    for tick in range(600):
        if tick % 3 == 0:                                   # a detection every 3rd tick
            actual = command + mismatch
            goal, bias = ft.track_update(goal, bias, actual + (tag - actual), tag - actual,
                                         0.5, D(2), 0.03, D(15))
        command = ft.rate_limit_step(command, goal, D(150), 0.02)
    assert abs(tag - (command + mismatch)) <= D(2) + 1e-9
    assert bias == pytest.approx(-mismatch, abs=D(3))


# ---------------------------------------------------------------- detection

def test_detects_marker_at_known_centre():
    centre = (900.0, 300.0)
    found = ft.TagDetector('DICT_5X5_250').detect(marker_image(3, centre))
    assert list(found) == [3]
    u, v, ids = ft.target_point(found)
    assert ids == (3,)
    assert (u, v) == pytest.approx(centre, abs=2.0)


def test_synthetic_detection_gives_expected_signs():
    # tag right of and below the centre: turn right (yaw down), look down (pitch up)
    found = ft.TagDetector().detect(marker_image(0, (900.0, 500.0)))
    u, v, _ = ft.target_point(found)
    yaw, pitch, err = ft.target_angles(u, v, W, H, 75.0, 0.0, D(10))
    assert yaw < 0 and pitch > D(10) and err > 0
    f = ft.focal_length_px(W, 75.0)
    assert yaw == pytest.approx(-math.atan((900 - 640) / f), abs=D(0.3))
    assert pitch == pytest.approx(D(10) + math.atan((500 - 360) / f), abs=D(0.3))
    # and the mirror image: left of and above the centre
    found = ft.TagDetector().detect(marker_image(0, (300.0, 200.0)))
    u, v, _ = ft.target_point(found)
    yaw, pitch, _ = ft.target_angles(u, v, W, H, 75.0, 0.0, D(10))
    assert yaw > 0 and pitch < D(10)


def test_no_marker_gives_no_target():
    blank = np.full((H, W, 3), 255, np.uint8)
    assert ft.TagDetector().detect(blank) == {}
    assert ft.target_point({}) is None


def test_wanted_ids_filter_and_mean_of_centres():
    img = marker_image(1, (400.0, 300.0))
    other = marker_image(2, (800.0, 500.0))
    img = np.minimum(img, other)                        # both markers on the same white image
    found = ft.TagDetector().detect(img)
    assert sorted(found) == [1, 2]
    u, v, ids = ft.target_point(found, {1, 2})
    assert ids == (1, 2)
    assert (u, v) == pytest.approx((600.0, 400.0), abs=2.0)
    u, v, ids = ft.target_point(found, {2})
    assert ids == (2,) and (u, v) == pytest.approx((800.0, 500.0), abs=2.0)
    assert ft.target_point(found, {7}) is None
    assert ft.target_point(found, None)[2] == (1, 2)


def test_unknown_dictionary_is_an_error():
    with pytest.raises(ValueError):
        ft.get_dictionary('DICT_NOT_REAL')
    with pytest.raises(ValueError):
        ft.get_dictionary('CV_8U')


def test_command_line_defaults_and_checks():
    args = ft.parse_args([])
    assert args.dict == 'DICT_5X5_250' and args.ids is None and args.hfov == 75.0
    assert (args.start_pitch, args.smooth, args.deadband) == (20.0, 0.5, 2.0)
    assert (args.latency, args.bias_gain, args.bias_limit) == (0.10, 0.03, 15.0)
    assert (args.max_yaw_speed, args.max_pitch_speed, args.max_body_speed) == (150.0, 100.0, 90.0)
    assert (args.yaw_limit, args.pan_limit) == (25.0, 90.0)
    assert (args.pitch_min, args.pitch_max, args.hold, args.duration) == (-20.0, 40.0, 1.0, 0.0)
    assert (args.roi_scale, args.detect_scale) == (4.0, 0.5)
    assert args.dry_run is False and args.no_body is False
    assert ft.parse_args(['--ids', '0', '1', '2', '3', '4', '--dry-run']).ids == [0, 1, 2, 3, 4]
    assert ft.parse_args(['--no-body']).no_body is True
    for bad in (['--smooth', '0'], ['--pitch-min', '50'], ['--dict', 'nope'], ['--hfov', '0'],
                ['--detect-scale', '0'], ['--latency', '-1'], ['--bias-gain', '-1'], ['--detect-scale', '1.5'], ['--roi-scale', '-1']):
        with pytest.raises(SystemExit):
            ft.parse_args(bad)


# ---------------------------------------------------------------- ROI tracking

def test_tag_side():
    found = ft.TagDetector().detect(marker_image(3, (900.0, 300.0), size=120))
    assert ft.tag_side(found) == pytest.approx(120, abs=3)
    assert ft.tag_side(found, {7}) == 0.0
    assert ft.tag_side({}) == 0.0


def test_roi_box_centred_and_sized_from_the_tag():
    x0, y0, x1, y1 = ft.roi_box((640, 360), 100, W, H, 4.0)
    assert (x1 - x0, y1 - y0) == (400, 400)
    assert ((x0 + x1) / 2, (y0 + y1) / 2) == (640, 360)


def test_roi_box_minimum_size():
    x0, y0, x1, y1 = ft.roi_box((640, 360), 10, W, H, 4.0)
    assert (x1 - x0, y1 - y0) == (160, 160)
    assert ft.roi_box((640, 360), 0, W, H, 0.0) == (560, 280, 720, 440)


def test_roi_box_stays_inside_the_image():
    assert ft.roi_box((0, 0), 100, W, H, 4.0) == (0, 0, 400, 400)
    assert ft.roi_box((W, H), 100, W, H, 4.0) == (W - 400, H - 400, W, H)
    assert ft.roi_box((-50, 900), 100, W, H, 4.0) == (0, H - 400, 400, H)
    x0, y0, x1, y1 = ft.roi_box((1270, 360), 100, W, H, 4.0)
    assert x1 == W and x1 - x0 == 400 and x0 <= 1270 <= x1          # shifted, not shrunk
    # bigger than the image: shrinks to the short side
    assert ft.roi_box((640, 360), 500, W, H, 4.0) == (280, 0, 1000, 720)


def _full_corners(image, tag_id):
    return ft.TagDetector().detect(ft.to_gray(image))[tag_id]


def test_roi_path_finds_the_marker_with_full_image_corners():
    image = marker_image(3, (900.0, 300.0), size=120)
    truth = _full_corners(image, 3)
    detector = ft.TagDetector()
    found, mode = ft.detect_tracked(detector, ft.to_gray(image), None, (905.0, 305.0, 120.0), 0.5, 4.0)
    assert mode == 'roi'
    assert list(found) == [3]
    assert found[3] == pytest.approx(truth, abs=0.01)               # offset back to full-res pixels
    u, v, _ = ft.target_point(found)
    assert (u, v) == pytest.approx((900.0, 300.0), abs=2.0)


def test_roi_crop_really_is_a_crop():
    """The ROI path must see only the crop: a second marker outside it is not reported."""
    image = np.minimum(marker_image(1, (900.0, 300.0)), marker_image(2, (200.0, 600.0)))
    found, mode = ft.detect_tracked(ft.TagDetector(), ft.to_gray(image), {1}, (900.0, 300.0, 120.0),
                                    0.5, 4.0)
    assert mode == 'roi' and list(found) == [1]


def test_roi_miss_falls_back_to_the_downscaled_full_frame():
    image = marker_image(3, (900.0, 300.0), size=120)
    truth = _full_corners(image, 3)
    found, mode = ft.detect_tracked(ft.TagDetector(), ft.to_gray(image), None, (200.0, 600.0, 120.0),
                                    0.5, 4.0)
    assert mode == 'full' and list(found) == [3]
    assert found[3] == pytest.approx(truth, abs=2.0)                # full-res coordinates
    # a crop holding only an unwanted tag counts as a miss too
    image = np.minimum(marker_image(5, (900.0, 300.0)), marker_image(1, (200.0, 600.0)))
    found, mode = ft.detect_tracked(ft.TagDetector(), ft.to_gray(image), {1}, (900.0, 300.0, 120.0),
                                    0.5, 4.0)
    assert mode == 'full' and ft.target_point(found, {1}) is not None


def test_nothing_seen_last_frame_uses_the_downscaled_full_frame():
    image = marker_image(3, (900.0, 300.0), size=120)
    truth = _full_corners(image, 3)
    for scale in (0.5, 1.0, 0.4):
        found, mode = ft.detect_tracked(ft.TagDetector(), ft.to_gray(image), None, None, scale, 4.0)
        assert mode == 'full' and list(found) == [3]
        assert found[3] == pytest.approx(truth, abs=2.5)


def test_roi_scale_zero_turns_roi_off():
    image = marker_image(3, (900.0, 300.0))
    _, mode = ft.detect_tracked(ft.TagDetector(), ft.to_gray(image), None, (900.0, 300.0, 120.0), 0.5, 0.0)
    assert mode == 'full'


def test_status_line_shows_detection_time_and_mode():
    line = ft.status_line(29.5, (1, 2), D(4), (D(3), D(20)), (D(1), D(21)), (D(2), D(22)), D(1.5),
                          0.0, 'tracking', False, 36.0, 'roi', (D(-2.5), D(1.0)))
    assert 'fps 29.5' in line and ' 36ms roi' in line and 'ids 1,2' in line
    assert 'rel start body' in line and 'body' in line and 'tracking' in line
    assert 'bias  -2.5   1.0' in line


# ---------------------------------------------------------------- control loop with a fake robot

class FakeMedia:
    def __init__(self, frame):
        self.frame = frame

    def get_frame(self):
        return None if self.frame is None else self.frame.copy()


class FakeMini:
    """Records every motion call. Its head sits at a fixed pose, like a robot that does not move."""

    def __init__(self, frame=None, head=(0.0, D(10)), body_yaw=0.0):
        self.media = FakeMedia(frame)
        self.pose = ft.head_pose(*head)
        self.body_yaw = body_yaw
        self.calls = []
        self.lock = threading.Lock()

    def _log(self, name, **kw):
        with self.lock:
            self.calls.append((name, dict(kw, t=time.monotonic())))

    def names(self):
        with self.lock:
            return [n for n, _ in self.calls]

    def sets(self):
        with self.lock:
            return [kw for n, kw in self.calls if n == 'set_target']

    def gotos(self):
        with self.lock:
            return [kw for n, kw in self.calls if n == 'goto_target']

    def get_current_head_pose(self):
        return self.pose

    def get_current_joint_positions(self):
        return ([self.body_yaw, 0, 0, 0, 0, 0, 0], [0.0, 0.0])

    def enable_motors(self, *a, **k):
        self._log('enable_motors')

    def disable_motors(self, *a, **k):
        self._log('disable_motors')

    def set_target(self, head=None, antennas=None, body_yaw=None):
        self._log('set_target', head=head, body_yaw=body_yaw)

    def goto_target(self, head=None, antennas=None, duration=0.5, method=None, body_yaw=0.0):
        self._log('goto_target', head=head, duration=duration, body_yaw=body_yaw)


class SimulatedMini(FakeMini):
    """A head with a first-order lag and a constant error, looking at a tag that may move.

    actual = lag(command + error). The camera runs at 30 fps and shows the head as it was
    `delay` seconds before the frame arrives, with the tag where it was then.
    get_current_head_pose() returns the actual pose now and records the true tag error.
    """

    def __init__(self, tag_dir, error=(D(10), -D(5)), tau=0.0, delay=0.0, hfov=75.0, **kw):
        super().__init__(**kw)
        self.tag_dir = tag_dir if callable(tag_dir) else (lambda t, d=tag_dir: d)
        self.error, self.tau, self.delay, self.hfov = np.array(error), tau, delay, hfov
        self.t0 = None
        start = np.array([0.0, D(10)]) + self.error
        self.segs = [(-1e9, start, start)]          # (time, actual then, target from then)
        self.errors = []                            # (t since start, tag - actual yaw, pitch)
        self.sim_lock = threading.Lock()
        self.media = FakeMedia(None)
        self.media.get_frame = self._get_frame

    def _actual_at(self, t):
        ts, x, tgt = [seg for seg in self.segs if seg[0] <= t][-1]
        if self.tau <= 0:
            return tgt
        return tgt + (x - tgt) * math.exp(-(t - ts) / self.tau)

    def _set_cmd(self, head):
        now = time.monotonic()
        with self.sim_lock:
            if self.t0 is None:
                self.t0 = now
            self.segs.append((now, self._actual_at(now), np.array(ft.pose_yaw_pitch(head)) + self.error))

    def set_target(self, head=None, antennas=None, body_yaw=None):
        self._set_cmd(head)
        super().set_target(head=head, body_yaw=body_yaw)

    def goto_target(self, head=None, antennas=None, duration=0.5, method=None, body_yaw=0.0):
        self._set_cmd(head)
        super().goto_target(head=head, duration=duration, body_yaw=body_yaw)

    def get_current_head_pose(self):
        now = time.monotonic()
        with self.sim_lock:
            yaw, pitch = self._actual_at(now)
            if self.t0 is not None:
                tag = self.tag_dir(now - self.t0)
                self.errors.append((now - self.t0, tag[0] - yaw, tag[1] - pitch))
        return ft.head_pose(yaw, pitch)

    def _get_frame(self):
        time.sleep(1 / 30)
        now = time.monotonic()
        with self.sim_lock:
            if self.t0 is None:
                return None
            yaw, pitch = self._actual_at(now - self.delay)
            tag = self.tag_dir(now - self.delay - self.t0)
        f = ft.focal_length_px(W, self.hfov)
        u = W / 2 + f * math.tan(yaw - tag[0])       # tag right of centre when the head yaw is larger
        v = H / 2 + f * math.tan(tag[1] - pitch)     # tag below centre when it is lower than the head looks
        return marker_image(0, (u, v))


def run_follow(mini, *extra):
    args = ft.parse_args(['--duration', '0.6', '--hold', '0.1', *extra])
    ft.follow(mini, args, threading.Event())
    return args


def yaw_of(kw):
    return ft.pose_yaw_pitch(kw['head'])[0]


def test_dry_run_sends_no_motor_commands(capsys):
    mini = FakeMini(marker_image(0, (900.0, 300.0)))
    run_follow(mini, '--dry-run')
    assert mini.names() == []
    out = capsys.readouterr().out
    assert 'dry-run' in out and 'fps' in out and 'ids 0' in out
    assert 'ms roi' in out                                 # first frame is full, the rest use the crop


def test_run_enables_streams_and_always_restores(capsys):
    mini = FakeMini(marker_image(0, (900.0, 300.0)), body_yaw=0.3)
    run_follow(mini)
    names = mini.names()
    assert names[0] == 'enable_motors' and names[1] == 'goto_target'
    assert names[-2:] == ['goto_target', 'disable_motors']
    assert 'set_target' in names
    gotos = mini.gotos()
    assert gotos[0]['duration'] == 2.0 and gotos[-1]['duration'] == 3.0
    assert gotos[0]['body_yaw'] is None                      # startup: the body stays where it is
    assert gotos[-1]['body_yaw'] == 0.3                      # shutdown: the body goes back too
    assert all(isinstance(kw['body_yaw'], float) for kw in mini.sets())
    assert np.allclose(gotos[-1]['head'], mini.pose)         # head back to the start pose
    assert ft.pose_yaw_pitch(gotos[0]['head']) == pytest.approx((0.3, D(20)))   # neutral: body yaw, 20 deg down
    capsys.readouterr()


def test_no_body_never_commands_the_body(capsys):
    mini = FakeMini(marker_image(0, (1100.0, 360.0)), body_yaw=0.3)
    run_follow(mini, '--no-body')
    assert mini.sets()
    assert all(kw['body_yaw'] is None for kw in mini.sets())
    assert all(kw['body_yaw'] is None for kw in mini.gotos())     # including the shutdown move
    # head only: pan limited to start body +- yaw_limit
    yaws = [yaw_of(kw) for kw in mini.sets()]
    assert min(yaws) >= 0.3 - D(25) - 1e-9 and max(yaws) <= 0.3 + 1e-9
    assert yaws[-1] < 0.3 - D(3)                                  # but it did turn right
    capsys.readouterr()


def test_tag_on_the_right_turns_head_and_body_right_within_limits(capsys):
    mini = FakeMini(marker_image(0, (1100.0, 360.0)))       # far right of centre, vertically centred
    run_follow(mini)
    sets = mini.sets()
    yaws = [yaw_of(kw) for kw in sets]
    bodies = [kw['body_yaw'] for kw in sets]
    assert yaws[-1] < D(-3) and bodies[-1] < D(-3)           # both turned right
    assert max(yaws) <= 1e-9 and max(bodies) <= 1e-9          # never left
    assert all(b <= a + 1e-9 for a, b in zip(yaws, yaws[1:]))        # monotonic
    assert all(abs(y - b) <= D(25) + 1e-9 for y, b in zip(yaws, bodies))   # head within yaw_limit of body
    assert max(abs(y - b) for y, b in zip(yaws, bodies)) > D(1)      # and the head does lead the body
    capsys.readouterr()


def test_body_rate_limit_and_pan_limit(capsys):
    mini = FakeMini(marker_image(0, (1100.0, 360.0)))       # tag stays far right: pan winds to its limit
    args = ft.parse_args(['--duration', '1.5', '--hold', '0.1', '--pan-limit', '20',
                          '--max-body-speed', '30'])
    ft.follow(mini, args, threading.Event())
    sets = mini.sets()
    t0 = sets[0]['t']
    yaws = [yaw_of(kw) for kw in sets]
    bodies = [kw['body_yaw'] for kw in sets]
    for kw in sets:                                          # body never faster than 30 deg/s overall
        assert abs(kw['body_yaw']) <= D(30) * (kw['t'] - t0 + 0.03) + 1e-9
    assert min(bodies) == pytest.approx(-D(20), abs=1e-9)      # reaches, and stops at, the pan limit
    assert min(bodies) >= -D(20) - 1e-9 and min(yaws) >= -D(20) - 1e-9
    assert [kw['t'] for kw in sets if kw['body_yaw'] <= -D(19.9)][0] - t0 >= 0.6   # 20 deg at 30 deg/s
    capsys.readouterr()


def test_bias_is_reset_when_searching(capsys):
    mini = FakeMini(None)
    t0 = time.monotonic()
    tag = marker_image(0, (900.0, 360.0))      # ~17 deg right: inside BIAS_WINDOW
    mini.media.get_frame = lambda: tag.copy() if time.monotonic() - t0 < 0.7 else None
    args = ft.parse_args(['--duration', '1.7', '--hold', '0.2'])
    ft.follow(mini, args, threading.Event())
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ' bias ' in ln]
    tracking = [ln for ln in lines if ln.endswith('tracking')]
    searching = [ln for ln in lines if ln.endswith('searching')]
    assert tracking and float(tracking[0].split(' bias ')[1].split()[0]) < -5.0   # winds up while seen
    assert searching and all('bias   0.0   0.0' in ln for ln in searching)


def test_head_rate_limit(capsys):
    mini = FakeMini(marker_image(0, (1100.0, 360.0)))
    run_follow(mini, '--max-yaw-speed', '60')
    sets = mini.sets()
    t0 = sets[0]['t']
    for kw in sets:
        assert abs(yaw_of(kw)) <= D(60) * (kw['t'] - t0 + 0.03) + 1e-9
    capsys.readouterr()


def test_simulated_head_with_constant_error_converges_to_centred(capsys):
    """Actual pose = command + (10 deg yaw, -5 deg pitch). The tag still ends up centred."""
    tag = (D(-15), D(30))
    mini = SimulatedMini(tag)
    args = ft.parse_args(['--duration', '4', '--max-yaw-speed', '60', '--max-pitch-speed', '40'])
    ft.follow(mini, args, threading.Event())
    capsys.readouterr()
    sets = mini.sets()
    # actual head pose at the end of the run (the last streamed command plus the constant error)
    yaw = yaw_of(sets[-1]) + D(10)
    pitch = ft.pose_yaw_pitch(sets[-1]['head'])[1] - D(5)
    assert abs(yaw - tag[0]) <= D(2.5)
    assert abs(pitch - tag[1]) <= D(2.5)


def test_step_response_with_motor_lag_camera_delay_and_mismatch(capsys):
    """Head lags its command (tau 0.15 s), frames are 0.1 s old, the actual pose is 10/-5 deg off
    the command. After the tag jumps 40 deg in yaw and 10 deg in pitch the head must settle on it
    with no overshoot beyond 5 deg and no oscillation.

    hfov is 100 deg in this simulation so that a 40 deg jump is still inside the image.
    """
    step_t = 1.5

    def tag(t):
        return (D(10), D(15)) if t < step_t else (D(-30), D(25))   # centred at first, then a jump

    mini = SimulatedMini(tag, tau=0.15, delay=0.10, hfov=100.0)
    ft.follow(mini, ft.parse_args(['--duration', '6', '--hfov', '100']), threading.Event())
    capsys.readouterr()
    err = np.array(mini.errors)
    t, ey, ep = err[:, 0], err[:, 1], err[:, 2]
    after = t > step_t
    assert ey[after][0] == pytest.approx(-D(40), abs=D(8))             # the jump was seen as 40 deg
    assert ey[after].max() <= D(5)                                     # yaw overshoot (error changes sign)
    assert ep[after].min() >= -D(5)                                    # pitch overshoot
    last = t > t.max() - 2.0
    assert np.abs(ey[last]).max() < D(3) and np.abs(ep[last]).max() < D(3)    # settled, not oscillating
    assert abs(ey[-1]) <= D(2.5) and abs(ep[-1]) <= D(2.5)


def test_lost_tag_holds_then_sweeps(capsys):
    mini = FakeMini(None)                                    # camera never delivers a frame
    args = ft.parse_args(['--duration', '2.0', '--hold', '0.8'])
    ft.follow(mini, args, threading.Event())
    yaws = np.array([yaw_of(kw) for kw in mini.sets()])
    n_hold = int(0.7 * ft.LOOP_HZ)
    assert np.allclose(yaws[:n_hold], 0.0, atol=1e-6)                # held at neutral
    assert yaws.max() > D(3)                                         # then swept
    assert np.abs(yaws).max() <= D(35) + 1e-6
    out = capsys.readouterr().out
    assert 'holding' in out and 'searching' in out


def test_stop_event_ends_the_run_and_restores(capsys):
    mini = FakeMini(None)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    args = ft.parse_args([])                                 # duration 0: only stop ends it
    ft.follow(mini, args, stop)
    assert mini.names()[-2:] == ['goto_target', 'disable_motors']
    capsys.readouterr()


def test_motors_disabled_even_if_the_loop_fails(capsys):
    mini = FakeMini(None)

    def boom(*a, **k):
        raise RuntimeError('daemon went away')
    mini.set_target = boom
    with pytest.raises(RuntimeError):
        ft.follow(mini, ft.parse_args(['--duration', '1']), threading.Event())
    assert mini.names()[-1] == 'disable_motors'
    capsys.readouterr()


def test_camera_thread_failure_is_reported_and_motors_disabled(capsys):
    mini = FakeMini(None)

    def bad_frame():
        raise OSError('camera unplugged')
    mini.media.get_frame = bad_frame
    with pytest.raises(RuntimeError, match='camera thread'):
        ft.follow(mini, ft.parse_args(['--duration', '2']), threading.Event())
    assert mini.names()[-1] == 'disable_motors'
    capsys.readouterr()
