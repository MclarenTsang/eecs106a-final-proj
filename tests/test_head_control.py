"""Offline tests for reachy_bridge/head_control.py: the shared camera, the head modes and the
operator port, with a fake robot. Nothing here needs the Reachy SDK or hardware."""
import math
import socket
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import follow_tags as ft
import head_control as hc
import pipeline
import protocol

D = math.radians
EMPTY = ft.Snapshot(0, (), None)


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


# ---------------------------------------------------------------- the shared camera

def test_tee_hands_each_frame_to_each_reader_once_and_never_drops_the_newest():
    frames = iter(range(1, 6))
    tee = hc.FrameTee(lambda: next(frames, None))
    a, b = tee.reader(), tee.reader()
    assert a.poll() is None
    tee.start()
    assert wait_for(lambda: tee._frame is not None and tee._frame.seq == 5)
    first = a.poll()
    assert first.seq == 5 and first.image == 5            # the newest, though 1-4 were skipped
    assert a.poll() is None                                # once only
    assert b.poll().seq == 5                               # another reader still gets it
    assert b.poll() is None
    tee.stop()


def test_tee_stamps_before_the_read_and_keeps_the_arrival_time():
    order = []
    sdk_threads = set()

    def clock():
        order.append('clock')
        return 1000.0 + len(order)

    def get_frame():
        order.append('read')
        sdk_threads.add(threading.get_ident())
        time.sleep(0.01)
        return np.zeros((2, 2))

    tee = hc.FrameTee(get_frame, clock=clock)
    reader = tee.reader()
    before = time.monotonic()
    tee.start()
    frame = reader.wait(2.0)
    tee.stop()
    assert order[:2] == ['clock', 'read']
    assert frame.stamp == 1001.0                           # taken before the read that returned it
    assert before <= frame.arrival <= time.monotonic()
    assert len(sdk_threads) == 1                           # one SDK reader, however many consumers


def test_tee_wait_returns_as_soon_as_a_frame_is_stored_and_none_when_stopped():
    release = threading.Event()

    def get_frame():
        release.wait(5.0)
        return 1

    tee = hc.FrameTee(get_frame)
    reader = tee.reader()
    tee.start()
    assert reader.wait(0.05) is None                       # nothing yet: times out
    started = time.monotonic()
    threading.Timer(0.1, release.set).start()
    assert reader.wait(2.0).image == 1
    assert time.monotonic() - started < 1.0
    tee.stop()


def test_tee_reports_a_camera_failure():
    failed = threading.Event()

    def get_frame():
        raise RuntimeError('camera gone')

    tee = hc.FrameTee(get_frame, on_error=failed.set)
    tee.start()
    assert failed.wait(2.0)
    assert isinstance(tee.error, RuntimeError)
    assert tee.reader().wait(0.05) is None


# ---------------------------------------------------------------- the head modes

class FakeMini:
    """Records every motion call; its head sits at a fixed pose."""

    def __init__(self, head=(0.0, D(10)), body_yaw=0.0, frame=None):
        self.pose = ft.head_pose(*head)
        self.body_yaw = body_yaw
        self.calls = []
        self.lock = threading.Lock()
        self.media = SimpleNamespace(get_frame=lambda: self._frame())
        self.image = np.full((72, 128, 3), 255, np.uint8) if frame is None else frame

    def _frame(self):
        time.sleep(0.02)
        return self.image.copy()

    def _log(self, name, **kw):
        with self.lock:
            self.calls.append((name, dict(kw, thread=threading.get_ident())))

    def names(self):
        with self.lock:
            return [n for n, _ in self.calls]

    def of(self, name):
        with self.lock:
            return [kw for n, kw in self.calls if n == name]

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


def make(mode='follow', body=0.0, argv=(), **kw):
    """A controller on a fake robot and a fake clock (a one-element list the test advances)."""
    args = ft.parse_args(['--hold', '1.0', *argv])
    t = [0.0]
    c = hc.HeadController(FakeMini(body_yaw=body), args, None, mode, clock=lambda: t[0],
                          log=lambda s: None, **kw)
    return c, t


def drive(c, t, seconds, snap=EMPTY, dt=0.02):
    """Tick every dt s of fake time; returns the commands."""
    out = []
    for _ in range(round(seconds / dt)):
        t[0] += dt
        out.append(c.tick(t[0], snap))
    return out


def snap_of(det):
    return ft.Snapshot(det.seq, det.ids, det)


def detection(seq, stamp, offset_yaw=0.0, offset_pitch=0.0, measured=(0.0, 0.0)):
    return ft.Detection(seq, stamp, offset_yaw, offset_pitch, measured[0], measured[1],
                        math.hypot(offset_yaw, offset_pitch), (0,))


def test_follow_turns_toward_a_tag_within_the_rate_limit_and_pan_range():
    c, t = make('follow')
    out = drive(c, t, 1.0, snap_of(detection(1, 0.0, offset_yaw=-D(20), measured=(0.0, D(20)))))
    pans = [cmd[0] for cmd in out]
    assert pans[-1] < -D(5)                                   # turned right toward the tag
    assert all(abs(b - a) <= D(150) * 0.02 + 1e-9 for a, b in zip(pans, pans[1:]))
    far = detection(2, t[0], offset_yaw=-D(80), measured=(-D(80), D(20)))
    out = drive(c, t, 3.0, snap_of(far))
    assert min(cmd[0] for cmd in out) >= -D(90) - 1e-9 and c.pan_cmd >= -D(90) - 1e-9   # pan range
    assert all(abs(h - c.body_cmd) <= D(25) + 1e-6 for h, _, _ in out[-1:])             # yaw limit


def test_follow_pitch_follows_the_tag_unless_no_pitch():
    seen = snap_of(detection(1, 0.0, offset_pitch=D(15), measured=(0.0, D(20))))
    c, t = make('follow')
    out = drive(c, t, 1.0, seen)
    assert out[-1][1] > D(20) + D(3)
    c, t = make('follow', no_pitch=True)
    out = drive(c, t, 1.0, seen)
    assert all(cmd[1] == pytest.approx(D(20)) for cmd in out)   # fixed at --start-pitch


def test_follow_holds_when_the_tag_is_lost_then_sweeps_around_the_last_pan():
    c, t = make('follow')
    out = drive(c, t, 0.5, snap_of(detection(1, 0.0, offset_yaw=-D(20), measured=(0.0, D(20)))))
    held = out[-1][0]
    out = drive(c, t, 0.5, snap_of(detection(1, 0.0, offset_yaw=-D(20), measured=(0.0, D(20)))))
    assert all(cmd[0] == pytest.approx(held, abs=D(0.5)) for cmd in out)    # holding
    out = drive(c, t, 3.0, snap_of(detection(1, 0.0, offset_yaw=-D(20), measured=(0.0, D(20)))))
    pans = [cmd[0] for cmd in out]
    assert max(pans) - min(pans) > D(10)                                     # sweeping
    assert max(pans) <= held + D(40) and min(pans) >= held - D(40)


def test_follow_with_no_tag_ever_seen_holds_then_sweeps_from_the_start():
    c, t = make('follow', body=0.3)
    out = drive(c, t, 0.9)
    assert all(cmd[0] == pytest.approx(0.3) for cmd in out)
    out = drive(c, t, 3.0)
    assert max(cmd[0] for cmd in out) - min(cmd[0] for cmd in out) > D(10)


def test_scan_stops_are_spaced_by_the_step_and_centred_in_the_pan_range():
    stops = hc.scan_stops(-D(90), D(90), D(25))
    assert len(stops) == 8 and stops[0] == pytest.approx(-D(87.5)) and stops[-1] == pytest.approx(D(87.5))
    assert np.diff(stops) == pytest.approx(D(25))
    assert hc.scan_stops(-D(25), D(25), D(25)) == pytest.approx([-D(25), 0.0, D(25)])
    assert hc.scan_stops(-D(10), D(10), D(25)) == pytest.approx([0.0])


def test_scan_starts_at_the_nearest_stop_and_goes_back_and_forth():
    c, t = make('scan', body=D(2), scan_step=90, scan_dwell=0.3)
    goals = []
    for _ in range(400):
        t[0] += 0.02
        c.tick(t[0], EMPTY)
        if not goals or c.goal[0] != goals[-1]:
            goals.append(c.goal[0])
    assert goals[:6] == pytest.approx([D(2), D(92), D(2), D(-88), D(2), D(92)], abs=D(3))
    assert c.stops == pytest.approx([D(2 - 90), D(2), D(2 + 90)])


def test_scan_dwell_counts_from_when_the_command_reaches_the_stop():
    c, t = make('scan', scan_step=90, scan_dwell=0.3)
    rows = []
    for _ in range(150):
        t[0] += 0.02
        c.tick(t[0], EMPTY)
        rows.append((t[0], c.goal[0], c.pan_cmd))
    top = D(90)
    set_at = next(tt for tt, g, _ in rows if g == pytest.approx(top))
    arrived = next(tt for tt, g, p in rows if g == pytest.approx(top) and abs(p - top) < 1e-6)
    left = next(tt for tt, g, _ in rows if tt > arrived and g != pytest.approx(top))
    assert arrived - set_at > 0.5                             # it took 90 deg / 150 deg/s to get there
    assert 0.3 <= left - arrived <= 0.3 + 0.025               # dwell from arrival, not from the goal


def test_scan_pitch_defaults_to_the_start_pitch_and_can_be_set():
    c, t = make('scan')
    drive(c, t, 2.0)
    assert c.pitch_cmd == pytest.approx(D(20))
    c, t = make('scan', scan_pitch=5.0)
    drive(c, t, 2.0)
    assert c.pitch_cmd == pytest.approx(D(5))
    c, t = make('scan', scan_pitch=-50.0)                     # beyond the limit: clamped
    drive(c, t, 3.0)
    assert c.pitch_cmd == pytest.approx(D(-20))


def test_manual_look_and_nudge_aim_within_the_limits():
    c, t = make('follow')
    c.look(D(30), D(5))
    assert c.mode == 'manual'
    drive(c, t, 2.0)
    assert (c.pan_cmd, c.pitch_cmd) == pytest.approx((D(30), D(5)))
    c.nudge(D(-10), D(10))
    drive(c, t, 1.0)
    assert (c.pan_cmd, c.pitch_cmd) == pytest.approx((D(20), D(15)))
    c.look(D(500), D(500))                                    # clamped
    drive(c, t, 4.0)
    assert (c.pan_cmd, c.pitch_cmd) == pytest.approx((D(90), D(40)))
    for _ in range(20):
        c.nudge(D(-30), D(-30))                               # nudges clamp too, they do not pile up
    assert c.aim == pytest.approx([D(-90), D(-20)])
    with pytest.raises(ValueError):
        c.look(float('nan'), 0.0)
    with pytest.raises(ValueError):
        c.nudge(0.0, float('inf'))
    with pytest.raises(ValueError):
        c.set_mode('sideways')


def test_nudge_from_another_mode_starts_at_the_current_command():
    c, t = make('scan', scan_step=90, scan_dwell=0.3)
    drive(c, t, 0.5)                                          # on its way to the 90 deg stop
    here = c.pan_cmd
    c.nudge(D(5), 0.0)
    assert c.mode == 'manual' and c.aim[0] == pytest.approx(here + D(5))


def test_entering_manual_holds_the_current_command():
    c, t = make('scan', scan_step=90, scan_dwell=0.3)
    drive(c, t, 0.5)
    c.set_mode('manual')
    before = (c.pan_cmd, c.pitch_cmd)
    out = drive(c, t, 1.0)
    assert all((cmd[0], cmd[1]) == pytest.approx(before) for cmd in out)


def test_switching_modes_never_jumps_and_resets_the_bias():
    c, t = make('follow')
    drive(c, t, 0.5, snap_of(detection(1, 0.0, offset_yaw=-D(10), measured=(0.0, D(20)))))
    assert c.bias[0] != 0.0
    last = c.tick(t[0], EMPTY)
    c.set_mode('scan')
    assert c.bias == [0.0, 0.0]
    for mode in ('scan', 'manual', 'follow', 'scan'):
        c.set_mode(mode)
        t[0] += 0.02
        cmd = c.tick(t[0], EMPTY)
        assert abs(cmd[0] - last[0]) <= D(150) * 0.02 + 1e-9
        assert abs(cmd[1] - last[1]) <= D(100) * 0.02 + 1e-9
        assert abs(cmd[2] - last[2]) <= D(90) * 0.02 + 1e-9
        last = cmd
        drive(c, t, 0.3)
        last = c.tick(t[0], EMPTY)


def test_entering_follow_behaves_as_at_start_up_and_ignores_an_old_detection():
    old = snap_of(detection(7, 0.0, offset_yaw=-D(20), measured=(0.0, D(20))))
    c, t = make('scan')
    drive(c, t, 0.5, old)                                     # the worker keeps its last detection
    c.set_mode('follow')
    pan = c.pan_cmd
    out = drive(c, t, 0.9, old)
    assert all(cmd[0] == pytest.approx(pan) for cmd in out)   # held for --hold, old detection unused
    out = drive(c, t, 3.0, old)
    assert max(cmd[0] for cmd in out) - min(cmd[0] for cmd in out) > D(10)    # then sweeps from here
    new = snap_of(detection(8, t[0], offset_yaw=-D(30), measured=(c.pan_cmd, D(20))))
    c.set_mode('manual')
    c.set_mode('follow')
    drive(c, t, 0.5)
    before = c.goal[0]
    c.tick(t[0] + 0.02, new)
    assert c.goal[0] < before - D(5)                             # a new detection is used


def test_no_body_keeps_the_body_command_and_limits_pan():
    c, t = make('follow', body=0.3, argv=['--no-body'])
    out = drive(c, t, 2.0, snap_of(detection(1, 0.0, offset_yaw=-D(60), measured=(0.3, D(20)))))
    assert all(cmd[2] == 0.3 for cmd in out)
    assert min(cmd[0] for cmd in out) >= 0.3 - D(25) - 1e-9


def test_moving_means_the_command_changed_in_the_last_0_4_s():
    c, t = make('manual')
    drive(c, t, 0.5)
    assert not c.moving_at(t[0])
    c.look(D(40), D(20))
    assert c.moving_at(t[0])                                  # re-aimed: not still, even before a tick
    drive(c, t, 0.1)                                          # moves from here to about 15 deg
    assert c.moving_at(t[0])
    arrived = None
    for _ in range(100):
        t[0] += 0.02
        c.tick(t[0], EMPTY)
        if abs(c.pan_cmd - D(40)) < 1e-9 and abs(c.body_cmd - D(40)) < 1e-9:
            arrived = arrived or t[0]
            if t[0] - arrived > 0.45:
                break
    assert c.moving_at(arrived - 0.05) and not c.moving_at(t[0])
    assert not c.moving_at(arrived + 0.5)
    assert c.moving_at(0.1)                                   # from before the look: not this aim


def test_returning_to_follow_goes_back_to_where_the_tag_was_last_seen():
    c, t = make('follow')
    drive(c, t, 1.0, snap_of(detection(1, 0.0, offset_yaw=D(30), measured=(0.0, D(20)))))
    home = c.goal[0]
    assert home > D(10)
    c.look(-D(40), D(20))
    drive(c, t, 2.0)
    assert c.pan_cmd == pytest.approx(-D(40))
    c.set_mode('follow')
    assert c.goal[0] == pytest.approx(home) and c.sweep_center == pytest.approx(home)
    drive(c, t, 0.9)                                          # still holding: no sweep yet
    assert c.pan_cmd == pytest.approx(home)


# ---------------------------------------------------------------- run: start-up, loop, parking

def test_run_enables_runs_the_modes_from_one_thread_and_parks():
    mini = FakeMini(body_yaw=0.3)
    args = ft.parse_args(['--duration', '0.5'])
    tee = hc.FrameTee(mini.media.get_frame)
    tee.start()
    c = hc.HeadController(mini, args, tee.reader(), 'scan', scan_step=45, log=lambda s: None)
    c.run(threading.Event())
    tee.stop()
    names = mini.names()
    assert names[:2] == ['enable_motors', 'goto_target'] and names[-2:] == ['goto_target', 'disable_motors']
    sets = mini.of('set_target')
    assert len(sets) > 10 and len({kw['thread'] for kw in sets}) == 1
    assert all(isinstance(kw['body_yaw'], float) for kw in sets)
    start, park = mini.of('goto_target')[0], mini.of('goto_target')[-1]
    assert start['duration'] == 2.0 and start['body_yaw'] is None
    assert park['duration'] == 3.0 and park['body_yaw'] == 0.3
    assert np.allclose(park['head'], mini.pose)
    assert c.history.newest() is not None


def test_run_dry_run_sends_nothing_and_stop_ends_it():
    mini = FakeMini()
    args = ft.parse_args(['--dry-run'])
    tee = hc.FrameTee(mini.media.get_frame)
    tee.start()
    c = hc.HeadController(mini, args, tee.reader(), 'follow', log=lambda s: None)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    c.run(stop)
    tee.stop()
    assert mini.names() == []


def test_ros_head_cmd_is_ignored_and_said_so_once():
    lines = []
    ignore = hc.IgnoreHeadCmd(log=lines.append)
    ignore.head_cmd(0.3)
    ignore.head_cmd(-0.3)
    assert len(lines) == 1 and 'head_cmd' in lines[0]


# ---------------------------------------------------------------- the operator port

class Operator:
    """An OperatorServer on an ephemeral loopback port, a camera feeding it, and a connected client."""

    def __init__(self, mode='follow', ros=False):
        self.mini = FakeMini()
        self.controller = hc.HeadController(self.mini, ft.parse_args([]), None, mode,
                                            log=lambda s: None)
        self.controller.history.add(time.monotonic(), 0.1, 0.2)
        image = np.full((720, 1280, 3), 200, np.uint8)
        self.tee = hc.FrameTee(lambda: (time.sleep(0.02), image)[1])
        self.tee.start()
        self.to_ros = []
        self.relay = pipeline.Relay()
        if ros:
            self.relay.sender = SimpleNamespace(control=self.to_ros.append)
        self.lines = []
        self.sock = hc.bind_operator(0)
        self.server = hc.OperatorServer(self.sock, self.controller, self.tee.reader(), self.relay,
                                        log=self.lines.append)
        self.server.start()
        self.client = self.connect()

    def connect(self):
        client = socket.create_connection(self.sock.getsockname())
        client.settimeout(5.0)
        return client

    def frame(self):
        while True:
            header, payload = protocol.receive(self.client)
            if header['type'] == 'frame':
                return header, payload

    def send(self, header):
        self.client.sendall(protocol.pack(header))

    def close(self):
        self.client.close()
        self.server.close()
        self.tee.stop()


@pytest.fixture
def operator():
    made = []

    def make_operator(**kw):
        made.append(Operator(**kw))
        return made[-1]
    yield make_operator
    for op in made:
        op.close()


def test_frames_carry_the_contract_fields_and_a_960_wide_jpeg(operator):
    cv2 = pytest.importorskip('cv2')
    op = operator()
    header, payload = op.frame()
    assert header['moving'] is True                 # the mode was entered under MOVE_WINDOW ago
    while header['moving']:
        header, payload = op.frame()
    assert header['type'] == 'frame' and header['bytes'] == len(payload)
    assert header['mode'] == 'follow' and header['moving'] is False and header['ros'] is False
    assert (header['width'], header['height']) == (1280, 720)       # the full-resolution frame
    assert header['head_yaw'] == pytest.approx(0.1) and header['head_pitch'] == pytest.approx(0.2)
    assert abs(time.time() - header['stamp']) < 5.0 and isinstance(header['seq'], int)
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (540, 960)


def test_frames_come_at_about_six_per_second_and_report_ros(operator):
    op = operator(ros=True)
    first, _ = op.frame()
    start = time.monotonic()
    seqs = []
    while time.monotonic() - start < 1.0:
        header, _ = op.frame()
        seqs.append(header['seq'])
        assert header['ros'] is True
    assert 3 <= len(seqs) <= 8 and seqs == sorted(seqs)


def test_mode_look_and_nudge_steer_the_controller(operator):
    op = operator()
    op.send({'type': 'mode', 'mode': 'scan'})
    assert wait_for(lambda: op.controller.mode == 'scan')
    op.send({'type': 'look', 'pan': 0.3, 'pitch': 0.1})
    assert wait_for(lambda: op.controller.mode == 'manual')
    assert op.controller.aim == pytest.approx([0.3, 0.1])
    op.send({'type': 'nudge', 'pan': -0.1, 'pitch': 0.05})
    assert wait_for(lambda: op.controller.aim[0] == pytest.approx(0.2))
    assert op.controller.aim == pytest.approx([0.2, 0.15])
    op.send({'type': 'look', 'pan': 10.0, 'pitch': 10.0})
    assert wait_for(lambda: op.controller.aim[0] == pytest.approx(D(90)))
    assert op.controller.aim[1] == pytest.approx(D(40))
    header, _ = op.frame()
    assert header['mode'] == 'manual'


def test_target_goes_to_ros_unchanged_and_the_head_goes_back_to_follow(operator):
    op = operator(mode='scan', ros=True)
    target = {'type': 'target', 'phrase': 'blue shoe', 'box': [10, 20, 110, 220], 'score': 0.9,
              'stamp': 1234.5}
    op.send(target)
    assert wait_for(lambda: op.controller.mode == 'follow')
    assert wait_for(lambda: len(op.to_ros) == 1)
    assert {k: v for k, v in op.to_ros[0].items() if k != 'bytes'} == target


def test_target_is_dropped_without_a_ros_client_but_still_switches_to_follow(operator):
    op = operator(mode='manual', ros=False)
    op.send({'type': 'target', 'phrase': 'cup', 'box': [1, 2, 3, 4], 'score': 0.8, 'stamp': 1.0})
    assert wait_for(lambda: op.controller.mode == 'follow')
    assert op.to_ros == [] and any('dropped' in line for line in op.lines)


def test_target_reaches_a_real_ros_client_through_the_pipeline_sender():
    a, b = socket.socketpair()
    relay = pipeline.Relay()
    assert not relay.connected and relay.send({'type': 'target'}) is False
    relay.sender = pipeline.Sender(a)
    assert relay.connected and relay.send({'type': 'target', 'phrase': 'x'})
    header, _ = protocol.receive(b)
    assert header['type'] == 'target' and header['phrase'] == 'x'
    b.close()
    a.close()
    assert relay.send({'type': 'target'}) is False         # the client left: no exception


def test_operator_leaving_restores_the_start_up_mode(operator):
    op = operator(mode='follow')
    op.send({'type': 'look', 'pan': 0.2, 'pitch': 0.1})
    assert wait_for(lambda: op.controller.mode == 'manual')
    op.client.close()
    assert wait_for(lambda: op.controller.mode == 'follow')
    assert wait_for(lambda: op.server._conn is None)
    op.client = op.connect()                               # and a new operator can connect
    assert op.frame()[0]['mode'] == 'follow'


def test_garbage_and_unknown_messages_are_ignored(operator):
    op = operator()
    bad_json = b'{nope'
    op.client.sendall(struct.pack('>I', len(bad_json)) + bad_json)
    not_a_dict = b'[1, 2]'
    op.client.sendall(struct.pack('>I', len(not_a_dict)) + not_a_dict)
    op.send({'type': 'bogus'})
    op.send({'mode': 'scan'})                              # no type
    op.send({'type': 'mode', 'mode': 'sideways'})
    op.send({'type': 'look', 'pan': 'left', 'pitch': 0.0})
    op.send({'type': 'look', 'pan': float('nan'), 'pitch': 0.0})
    op.send({'type': 'nudge', 'pan': 0.1})                 # missing field
    op.send({'type': 'nudge', 'pan': -0.2, 'pitch': 0.0})  # the first good one
    assert wait_for(lambda: op.controller.mode == 'manual')
    assert op.controller.aim[0] == pytest.approx(-0.2)     # only the good nudge took effect
    assert op.frame()[0]['mode'] == 'manual'               # still streaming
    assert len(op.lines) >= 7


def test_a_second_operator_is_refused_while_one_is_connected(operator):
    op = operator()
    other = op.connect()
    other.settimeout(2.0)
    assert other.recv(1) == b''                            # closed on us
    other.close()
    assert op.frame()[0]['type'] == 'frame'                # the first one is unaffected


def test_a_taken_operator_port_fails_with_a_message_that_names_the_cause():
    first = hc.bind_operator(0)
    try:
        with pytest.raises(RuntimeError, match='preview_stream.py'):
            hc.bind_operator(first.getsockname()[1])
    finally:
        first.close()
