"""The bridge's threaded frame loop (reachy_bridge/pipeline.py), with a fake robot and encoder.

A real socket pair stands in for the network. time.sleep stands in for the
camera and for JPEG encoding; like cv2.imencode it lets other threads run.
"""
import socket
import threading
import time

import numpy as np
import pytest

import pipeline
import protocol


class FakeRobot:
    def __init__(self, fps=60.0, yaw=0.25):
        self.period = 1.0 / fps
        self.yaw = yaw
        self.frames = 0
        self.commands = []

    def get_frame(self):
        time.sleep(self.period)
        self.frames += 1
        return np.full((4, 4), self.frames % 256, dtype=np.uint8)

    def head_yaw(self):
        return self.yaw

    def head_cmd(self, pan):
        self.commands.append(pan)


def slow_encoder(seconds):
    def encode(image):
        time.sleep(seconds)
        return bytes(image.ravel())
    return encode


class Bridge:
    """Runs pipeline.serve on one end of a socket pair, in a thread."""

    def __init__(self, robot, encode, workers=2, clock=time.time, push_after=0.0):
        self.server, self.client = socket.socketpair()
        self.client.settimeout(5.0)
        self.error = None
        self.lines = []
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       args=(robot, encode, workers, clock, push_after))
        self.thread.start()

    def _run(self, robot, encode, workers, clock, push_after):
        try:
            pipeline.serve(robot, self.server, encode, workers=workers, stats_period=0.5,
                           clock=clock, log=self.lines.append, push_after=push_after)
        except Exception as err:            # noqa: BLE001
            self.error = err
        finally:
            self.server.close()

    def next(self, kind):
        while True:
            header, payload = protocol.receive(self.client)
            if header['type'] == kind:
                return header, payload

    def frames(self, seconds):
        out = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            out.append(self.next('frame'))
        return out

    def close(self):
        self.client.close()
        self.thread.join(timeout=5.0)


def test_frames_carry_stamp_yaw_and_increasing_numbers():
    bridge = Bridge(FakeRobot(yaw=0.25), slow_encoder(0.01), workers=3)
    try:
        frames = [bridge.next('frame') for _ in range(16)]
    finally:
        bridge.close()
    seqs = [h['seq'] for h, _ in frames]
    stamps = [h['stamp'] for h, _ in frames]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)     # never backwards, no repeats
    assert stamps == sorted(stamps)
    assert all(h['head_yaw'] == pytest.approx(0.25) for h, _ in frames[5:])
    assert all(len(p) == h['bytes'] == 16 for h, p in frames)


def test_encoder_workers_can_encode_concurrently():
    """All three workers can start an encode while their peers are blocked."""
    running = threading.Event()
    barrier = threading.Barrier(3, action=running.set)

    def encode(image):
        if not running.is_set():
            barrier.wait(timeout=5.0)
        return bytes(image.ravel())

    bridge = Bridge(FakeRobot(), encode, workers=3)
    try:
        assert running.wait(5.0)
        header, payload = bridge.next('frame')
        assert len(payload) == header['bytes'] == 16
    finally:
        bridge.close()


def test_frames_arrive_while_the_head_pose_read_is_blocked():
    reading_yaw = threading.Event()
    release_yaw = threading.Event()

    class BlockingYaw(FakeRobot):
        def head_yaw(self):
            reading_yaw.set()
            release_yaw.wait(5.0)
            return 0.1

    bridge = Bridge(BlockingYaw(), slow_encoder(0.005))
    try:
        assert reading_yaw.wait(5.0)
        header, _ = bridge.next('frame')
        assert header['head_yaw'] is None
    finally:
        release_yaw.set()
        bridge.close()


def test_answers_clock_sync_with_its_own_clock():
    bridge = Bridge(FakeRobot(), slow_encoder(0.01), clock=lambda: time.time() - 7.5)
    try:
        sync = protocol.ClockSync()
        for _ in range(5):
            bridge.client.sendall(protocol.sync_request())
            header, _ = bridge.next('sync_rep')
            sync.add(header['t0'], header['t1'], time.time())
        frame, _ = bridge.next('frame')
    finally:
        bridge.close()
    assert sync.offset == pytest.approx(-7.5, abs=0.05)
    # Converted with the sync, the frame stamp is a moment ago in our clock.
    assert 0.0 <= time.time() - sync.to_local(frame['stamp']) < 0.5


def test_head_commands_reach_the_robot():
    robot = FakeRobot()
    bridge = Bridge(robot, slow_encoder(0.01))
    try:
        bridge.client.sendall(protocol.pack({'type': 'head_cmd', 'pan': -0.7}) +
                              protocol.sync_request())
        bridge.next('sync_rep')  # The same listener processes both messages in order.
    finally:
        bridge.close()
    assert robot.commands == [-0.7]


def test_stats_name_the_stages():
    bridge = Bridge(FakeRobot(), slow_encoder(0.02))
    try:
        bridge.frames(1.2)
    finally:
        bridge.close()
    line = next(line for line in bridge.lines if 'encode' in line)
    assert 'fps' in line and 'grab' in line and 'send' in line


def test_client_leaving_ends_serve_and_its_threads():
    before = threading.active_count()
    bridge = Bridge(FakeRobot(), slow_encoder(0.01), workers=2)
    bridge.frames(0.3)
    bridge.close()
    assert not bridge.thread.is_alive()
    assert isinstance(bridge.error, ConnectionError)
    time.sleep(0.3)
    assert threading.active_count() <= before + 1     # at most the blocked listener lingers


def test_latest_frame_hands_each_frame_out_once():
    latest = pipeline.LatestFrame()
    stop = threading.Event()
    latest.put('a', 1.0, 0.0)
    latest.put('b', 2.0, 0.0)                         # 'a' is overwritten, never sent
    assert latest.take(stop)[1] == 'b'
    assert latest.take(stop, timeout=0.05) is None    # nothing new
    stop.set()
    latest.put('c', 3.0, 0.0)
    assert latest.take(stop) is None                  # stopping wins


def test_sender_drops_a_frame_that_would_go_backwards():
    a, b = socket.socketpair()
    try:
        sender = pipeline.Sender(a)
        assert sender.frame(2, {'type': 'frame', 'stamp': 2.0, 'head_yaw': 0.0}, b'new')
        assert not sender.frame(1, {'type': 'frame', 'stamp': 1.0, 'head_yaw': 0.0}, b'old')
        header, payload = protocol.receive(b)
        assert header['seq'] == 2 and payload == b'new'
    finally:
        a.close()
        b.close()


def test_sender_counts_requests_once_the_client_asks():
    a, b = socket.socketpair()
    try:
        sender = pipeline.Sender(a, push_after=0.0)
        stop = threading.Event()
        assert sender.reserve(stop) and sender.reserve(stop)    # old client: push mode
        sender.grant()
        assert sender.reserve(stop)                              # the one request
        assert not sender.reserve(stop, timeout=0.05)            # nothing left
        sender.unreserve()                                       # frame not sent, give it back
        assert sender.reserve(stop)
    finally:
        a.close()
        b.close()


def test_after_the_first_request_sends_one_frame_per_request():
    bridge = Bridge(FakeRobot(), slow_encoder(0.001))
    try:
        bridge.client.sendall(protocol.frame_request())
        bridge.client.settimeout(0.5)
        with pytest.raises(socket.timeout):     # frames pushed before the request, then quiet
            while True:
                bridge.next('frame')
        bridge.client.settimeout(5.0)
        for _ in range(3):
            bridge.client.sendall(protocol.frame_request())
        seqs = [bridge.next('frame')[0]['seq'] for _ in range(3)]
        assert seqs == sorted(seqs)
        bridge.client.settimeout(0.5)
        with pytest.raises(socket.timeout):     # exactly three, no more
            bridge.next('frame')
    finally:
        bridge.close()


def test_new_client_gets_nothing_until_it_asks():
    a, b = socket.socketpair()
    try:
        sender = pipeline.Sender(a, push_after=10.0)
        stop = threading.Event()
        assert not sender.reserve(stop, timeout=0.05)            # no request yet: wait
        sender.grant()
        assert sender.reserve(stop)
        assert not sender.reserve(stop, timeout=0.05)
    finally:
        a.close()
        b.close()


def test_no_frames_pile_up_before_the_first_request():
    bridge = Bridge(FakeRobot(), slow_encoder(0.001), push_after=10.0)
    try:
        bridge.client.settimeout(0.3)
        with pytest.raises(socket.timeout):     # connected, not asked: nothing sent
            bridge.next('frame')
        bridge.client.settimeout(5.0)
        for _ in range(protocol.FRAMES_IN_FLIGHT):
            bridge.client.sendall(protocol.frame_request())
        for _ in range(protocol.FRAMES_IN_FLIGHT):
            bridge.next('frame')
        bridge.client.settimeout(0.3)
        with pytest.raises(socket.timeout):     # exactly the frames asked for
            bridge.next('frame')
    finally:
        bridge.close()


def test_old_client_that_never_asks_still_gets_frames():
    bridge = Bridge(FakeRobot(), slow_encoder(0.001), push_after=0.2)
    try:
        assert len(bridge.frames(0.5)) > 2
    finally:
        bridge.close()
