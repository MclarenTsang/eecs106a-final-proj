"""Exercise the camera receiver with the same wire bytes as the robot side."""
import io
import json
import threading
from pathlib import Path

import numpy as np
import pytest

import fake_ros
from reachy_bridge import protocol

cv2 = pytest.importorskip('cv2')
CAMERA = (Path(__file__).resolve().parents[1] /
          'src/eye_perception/config/camera.yaml')


def test_sync_relay_and_publish_frame(monkeypatch):
    mod = fake_ros.load('eye_bringup.reachy_bridge_node', monkeypatch,
                        {'host': 'unused', 'camera_file': str(CAMERA)})
    monkeypatch.setattr(threading.Thread, 'start', lambda self: None)
    node = mod.ReachyBridgeNode()
    monkeypatch.setattr(mod.time, 'time', lambda: 100.0)
    node.on_pan(fake_ros.Float64(1.05))

    image = np.zeros((node.camera['height'], node.camera['width'], 3), dtype=np.uint8)
    ok, jpeg = cv2.imencode('.jpg', image)
    assert ok
    messages = (protocol.pack({'type': 'frame', 'stamp': 92.0}, jpeg.tobytes()) +
                protocol.pack({'type': 'sync_rep', 't0': 100.0, 't1': 92.5}) +
                protocol.pack({'type': 'frame', 'stamp': 92.3, 'head_yaw': 0.4}, jpeg.tobytes()))

    class Stream:
        def __init__(self):
            self.input = io.BytesIO(messages)
            self.output = []

        def recv(self, count):
            return self.input.read(count)

        def sendall(self, data):
            self.output.append(data)

    conn = Stream()
    with pytest.raises(ConnectionError):
        node.stream(conn)
    node.publish_latest()

    sent = [m for m in conn.output if m != protocol.frame_request()]
    assert sent[0] == protocol.sync_request(100.0)
    assert sent[1] == protocol.pack({'type': 'head_cmd', 'pan': 1.05})
    # two requests up front, then one more for each of the two frames received
    assert conn.output.count(protocol.frame_request()) == protocol.FRAMES_IN_FLIGHT + 2
    image_msg = node.pubs['/image_raw'].last
    info = node.pubs['/camera_info'].last
    yaw = node.pubs['/eye/head_yaw'].last
    assert len(node.pubs['/image_raw'].sent) == 1
    assert image_msg.header is info.header is yaw.header
    assert (info.header.stamp.sec, info.header.stamp.nanosec) == (99, 800_000_000)
    assert (info.height, info.width) == image.shape[:2]
    assert info.k == node.camera['K'].ravel().tolist()
    assert yaw.vector.z == 0.4


class Replay:
    """Feeds `messages` to node.stream() and records what it sends back."""

    def __init__(self, messages):
        self.input = io.BytesIO(messages)
        self.output = []

    def recv(self, count):
        return self.input.read(count)

    def sendall(self, data):
        self.output.append(data)


def test_head_pitch_and_operator_target_are_published(monkeypatch):
    mod = fake_ros.load('eye_bringup.reachy_bridge_node', monkeypatch,
                        {'host': 'unused', 'camera_file': str(CAMERA)})
    monkeypatch.setattr(threading.Thread, 'start', lambda self: None)
    node = mod.ReachyBridgeNode()
    monkeypatch.setattr(mod.time, 'time', lambda: 100.0)

    image = np.zeros((node.camera['height'], node.camera['width'], 3), dtype=np.uint8)
    ok, jpeg = cv2.imencode('.jpg', image)
    assert ok
    target = {'type': 'target', 'phrase': 'blue shoe', 'box': [350, 225, 430, 280],
              'score': 0.41, 'stamp': 92.0}
    messages = (protocol.pack(target) +                                    # sync not ready: dropped
                protocol.pack({'type': 'sync_rep', 't0': 100.0, 't1': 92.5}) +
                protocol.pack(dict(target, box=[1, 2, 3])) +               # malformed: dropped
                protocol.pack(dict(target, score=float('nan'))) +
                protocol.pack(dict(target, phrase=7)) +
                protocol.pack(dict(target, stamp='soon')) +
                protocol.pack(target) +
                protocol.pack({'type': 'frame', 'stamp': 92.3, 'head_yaw': 0.4,
                               'head_pitch': 0.15}, jpeg.tobytes()))
    with pytest.raises(ConnectionError):
        node.stream(Replay(messages))
    assert node.pubs['/eye/operator_target'].sent == []                 # nothing from the receiver
    node.publish_latest()

    sent = node.pubs['/eye/operator_target'].sent
    assert len(sent) == 1
    assert json.loads(sent[0].data) == {'phrase': 'blue shoe', 'box': [350, 225, 430, 280],
                                        'score': 0.41, 'stamp_ns': 99_500_000_000}
    yaw = node.pubs['/eye/head_yaw'].last
    assert (yaw.vector.z, yaw.vector.y) == (0.4, 0.15)
    node.publish_latest()
    assert len(node.pubs['/eye/operator_target'].sent) == 1             # published once


def test_a_frame_without_head_pitch_leaves_vector_y_at_zero(monkeypatch):
    mod = fake_ros.load('eye_bringup.reachy_bridge_node', monkeypatch,
                        {'host': 'unused', 'camera_file': str(CAMERA)})
    monkeypatch.setattr(threading.Thread, 'start', lambda self: None)
    node = mod.ReachyBridgeNode()
    monkeypatch.setattr(mod.time, 'time', lambda: 100.0)
    image = np.zeros((node.camera['height'], node.camera['width'], 3), dtype=np.uint8)
    ok, jpeg = cv2.imencode('.jpg', image)
    messages = (protocol.pack({'type': 'sync_rep', 't0': 100.0, 't1': 92.5}) +
                protocol.pack({'type': 'frame', 'stamp': 92.3, 'head_yaw': 0.4}, jpeg.tobytes()))
    with pytest.raises(ConnectionError):
        node.stream(Replay(messages))
    node.publish_latest()
    assert node.pubs['/eye/head_yaw'].last.vector.y == 0.0
