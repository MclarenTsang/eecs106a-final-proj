"""The three halves of search-then-follow joined up: the bridge's real operator server, the preview
tool's real client and search rules, and the ROS side's real parsing of what comes out. Only the
robot, the detector and ROS itself are fakes."""
import socket
import threading
import time
from types import SimpleNamespace

import pytest

import fake_ros
import preview_reachy_vision as tool
from eye_mission.open_vision import Detection
from eye_mission.operator_target import parse_target
from test_head_control import Operator


# The fake camera's frames are plain grey, so the phrase names no colour.
class OneShoe:
    def load(self):
        pass

    def __call__(self, frame, phrase):
        return [Detection((96., 54., 192., 162.), 0.5)]         # in the 960 x 540 preview frame


def wait_for(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.01)


@pytest.mark.parametrize('style, first_mode', [('auto', 'scan'), ('manual', 'manual')])
def test_find_isolates_the_object_and_ros_gets_a_target_it_can_use(monkeypatch, style, first_mode):
    pytest.importorskip('cv2')
    bridge = Operator(ros=True)                 # connects a client of its own; free the one slot
    wait_for(lambda: bridge.server._conn is not None)
    bridge.client.close()
    wait_for(lambda: bridge.server._conn is None)
    modes = []
    enter = bridge.controller._enter
    monkeypatch.setattr(bridge.controller, '_enter', lambda mode: (modes.append(mode), enter(mode))[1])
    preview = tool.Preview('shoe')
    sock = socket.create_connection(bridge.sock.getsockname())

    def read():
        try:
            tool.read_stream(sock, preview)
        except (OSError, ValueError):
            pass

    for work, args in ((read, ()), (tool.writer_loop, (preview,)),
                       (tool.detect_loop, (preview, OneShoe()))):
        threading.Thread(target=work, args=args, daemon=True).start()
    try:
        wait_for(lambda: preview.status()['operator'] and preview.captures > 0)
        assert preview.status()['bridge_mode'] == 'follow' and preview.status()['base_station']
        assert tool.run_command(preview, '/search/style', {'style': style}) == 200
        assert tool.run_command(preview, '/search/start', {'query': 'shoe'}) == 200
        wait_for(lambda: bridge.to_ros)
        wait_for(lambda: bridge.controller.mode == 'follow')
    finally:
        sock.close()
        bridge.close()
    assert modes[0] == first_mode and modes[-1] == 'follow'
    if style == 'auto':                         # went back to where the frame was taken, and held
        assert modes == ['scan', 'manual', 'follow']
        assert bridge.controller.aim == pytest.approx([0.1, 0.2])
    assert 'Sent shoe' in preview.search.message

    # what the bridge handed to ROS goes through the bridge node and the mission's parser unchanged
    message, = bridge.to_ros
    assert message['box'] == pytest.approx([128.0, 72.0, 256.0, 216.0])    # scaled up to 1280 x 720
    node = fake_ros.load('eye_bringup.reachy_bridge_node', monkeypatch, {})
    text = node.target_json(message, SimpleNamespace(to_local=lambda stamp: stamp + 5.0))
    target = parse_target(text)
    assert target.phrase == 'shoe' and target.box == pytest.approx((128.0, 72.0, 256.0, 216.0))
    assert target.stamp_ns == round((message['stamp'] + 5.0) * 1e9)
    assert abs(time.time() - message['stamp']) < 10.0
