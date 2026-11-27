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


class SlowYaw(FakeRobot):
    def head_yaw(self):
        time.sleep(0.2)                     # a sluggish daemon
        return 0.1


def slow_encoder(seconds):
    def encode(image):
        time.sleep(seconds)
        return bytes(image.ravel())
    return encode


class Bridge:
    """Runs pipeline.serve on one end of a socket pair, in a thread."""

    def __init__(self, robot, encode, workers=2, clock=time.time):
        self.server, self.client = socket.socketpair()
        self.client.settimeout(5.0)
        self.error = None
        self.lines = []
        self.thread = threading.Thread(target=self._run, args=(robot, encode, workers, clock),
                                       daemon=True)
        self.thread.start()

    def _run(self, robot, encode, workers, clock):
        try:
            pipeline.serve(robot, self.server, encode, workers=workers, stats_period=0.5,
                           clock=clock, log=self.lines.append)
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


def fps(robot, encode_seconds, workers, seconds=2.0):
    bridge = Bridge(robot, slow_encoder(encode_seconds), workers)
    try:
        bridge.frames(0.3)                  # let it get going
        return len(bridge.frames(seconds)) / seconds
    finally:
        bridge.close()


def test_frames_carry_stamp_yaw_and_increasing_numbers():
    bridge = Bridge(FakeRobot(yaw=0.25), slow_encoder(0.01), workers=3)
    try:
        frames = bridge.frames(1.0)
    finally:
        bridge.close()
    assert len(frames) > 10
    seqs = [h['seq'] for h, _ in frames]
    stamps = [h['stamp'] for h, _ in frames]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)     # never backwards, no repeats
    assert stamps == sorted(stamps)
    assert all(h['head_yaw'] == pytest.approx(0.25) for h, _ in frames[5:])
    assert all(len(p) == h['bytes'] == 16 for h, p in frames)


def test_more_encoders_send_more_frames_when_encoding_is_the_bottleneck():
    """The old single loop: one 100 ms encode per frame caps it near 10 fps."""
    one = fps(FakeRobot(fps=60), 0.1, workers=1)
    three = fps(FakeRobot(fps=60), 0.1, workers=3)
    assert 6 < one < 12
    assert three > 2.2 * one


def test_a_slow_head_pose_read_does_not_slow_the_frames():
    assert fps(SlowYaw(fps=30), 0.005, workers=2, seconds=1.5) > 20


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
        bridge.client.sendall(protocol.pack({'type': 'head_cmd', 'pan': -0.7}))
        bridge.frames(0.3)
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
