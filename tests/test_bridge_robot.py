"""Exercise the real bridge adapter without requiring the Reachy SDK or hardware."""
import importlib.util
import math
import socket
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pipeline
import protocol
import pytest


@pytest.fixture
def bridge_module(monkeypatch):
    sdk = types.ModuleType('reachy_mini')
    sdk.ReachyMini = object
    monkeypatch.setitem(sys.modules, 'reachy_mini', sdk)
    spec = importlib.util.spec_from_file_location(
        'bridge_under_test', Path(__file__).resolve().parents[1] / 'reachy_bridge' / 'bridge.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Mini:
    def __init__(self):
        pitch, roll, yaw = 0.4, -0.2, 0.3
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        self.pose = np.eye(4)
        self.pose[:3, :3] = rz @ ry @ rx
        self.pose[:3, 3] = [0.01, 0.02, 0.03]
        self.calls = []
        self.media = self

    def get_current_head_pose(self):
        return self.pose.copy()

    def get_frame(self):
        time.sleep(0.01)
        return b'frame'

    def goto_target(self, **kwargs):
        self.calls.append(kwargs)


@pytest.mark.parametrize('requested,expected', [(-10.0, -155.0), (-0.2, math.degrees(-0.2)),
                                               (0.2, math.degrees(0.2)), (10.0, 155.0)])
def test_actual_adapter_preserves_baseline_and_limits_pan(bridge_module, requested, expected):
    mini = Mini()
    robot = bridge_module.Robot(mini)
    robot.head_cmd(requested)
    call = mini.calls[-1]
    target = call['head']
    pan = math.radians(expected)
    assert math.atan2(target[1, 0], target[0, 0]) == pytest.approx(pan)
    # Left multiplication by yaw leaves the baseline's pitch and roll unchanged.
    assert target[2, :3] == pytest.approx(mini.pose[2, :3])
    assert target[:3, 3] == pytest.approx(mini.pose[:3, 3])
    assert call['body_yaw'] == pytest.approx(pan - max(-math.pi / 4, min(math.pi / 4, pan)))
    assert call['duration'] == 0.3


def test_nonfinite_commands_are_ignored(bridge_module):
    mini = Mini()
    robot = bridge_module.Robot(mini)
    for pan in [float('nan'), float('inf'), -float('inf')]:
        robot.head_cmd(pan)
    assert not mini.calls


def test_actual_adapter_stream_survives_command_and_reconnect(bridge_module):
    mini = Mini()
    robot = bridge_module.Robot(mini)
    errors = []
    for pan in (0.1, -0.1):
        server, client = socket.socketpair()
        client.settimeout(3)

        def serve(server=server):
            try:
                pipeline.serve(robot, server, lambda image: image, stats_period=0)
            except Exception as exc:  # noqa: BLE001  record shutdown for assertion
                errors.append(exc)
            finally:
                server.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            client.sendall(protocol.pack({'type': 'head_cmd', 'pan': pan}) + protocol.sync_request()
                           + protocol.frame_request())     # no frames until the client asks
            kinds = set()
            while kinds != {'frame', 'sync_rep'}:
                header, _ = protocol.receive(client)
                kinds.add(header['type'])
        finally:
            client.close()
            thread.join(timeout=3)
        assert not thread.is_alive()
    assert len(mini.calls) == 2
    assert len(errors) == 2 and all(isinstance(e, ConnectionError) for e in errors)


@pytest.mark.parametrize('action', ['nod', 'shake', 'look', 'celebrate'])
def test_expressions_restore_view_and_antennas(bridge_module, action):
    mini = Mini()
    mini.get_present_antenna_joint_positions = lambda: [.1, -.1]
    robot = bridge_module.Robot(mini)
    robot.expressions.play(action, 1.2)
    assert len(mini.calls) >= 2
    assert not np.allclose(mini.calls[0]['head'], mini.pose)
    assert np.allclose(mini.calls[-1]['head'], mini.pose)
    assert all('body_yaw' not in c for c in mini.calls)
    if action == 'celebrate':
        assert np.allclose(mini.calls[-1]['antennas'], [.1, -.1])
        assert mini.calls[0]['antennas'][0] > mini.calls[1]['antennas'][0]


def test_gestures_yield_to_tracker_and_ignore_bad_commands(bridge_module):
    mini = Mini()
    expressions = bridge_module.Robot(mini).expressions
    expressions.request('unknown')
    expressions.request('look', float('nan'))
    expressions.tracking.set()
    expressions.request('nod')
    assert not mini.calls
