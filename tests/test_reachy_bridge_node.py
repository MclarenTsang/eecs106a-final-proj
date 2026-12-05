"""Exercise the camera receiver with the same wire bytes as the robot side."""
import io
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
