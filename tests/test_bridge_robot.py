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


# ---------------------------------------------------------------- --mode (head_control)

def test_without_mode_the_arguments_and_errors_are_what_they_were(bridge_module):
    args = bridge_module.parse_args(['--encoders', '3', '--scale', '0.5', '--reachy-ip', '1.2.3.4'])
    assert (args.mode, args.follow, args.encoders, args.scale, args.reachy_ip) == (None, None, 3, 0.5, '1.2.3.4')
    with pytest.raises(SystemExit):                  # a follower flag alone is still an error
        bridge_module.parse_args(['--ids', '1'])
    with pytest.raises(SystemExit):
        bridge_module.parse_args(['--bogus'])


def test_mode_takes_the_follower_flags_and_the_new_ones(bridge_module):
    args = bridge_module.parse_args(['--mode', 'scan', '--ids', '0', '1', '--no-body', '--hold', '3',
                                     '--scan-step', '30', '--scan-dwell', '1.5', '--scan-pitch', '5',
                                     '--no-pitch', '--reachy-ip', '1.2.3.4', '--encoders', '3'])
    assert args.mode == 'scan' and (args.scan_step, args.scan_dwell, args.scan_pitch) == (30, 1.5, 5)
    assert args.no_pitch and args.reachy_ip == '1.2.3.4' and args.encoders == 3
    assert args.follow.ids == [0, 1] and args.follow.no_body and args.follow.hold == 3
    assert args.follow.start_pitch == 20.0                    # follower defaults are kept
    defaults = bridge_module.parse_args(['--mode', 'follow'])
    assert (defaults.scan_step, defaults.scan_dwell, defaults.scan_pitch, defaults.no_pitch) == (
        25.0, 2.5, None, False)
    for bad in (['--mode', 'spin'], ['--mode', 'scan', '--smooth', '0'], ['--mode', 'scan', '--bogus'],
                ['--mode', 'scan', '--scan-step', '0']):
        with pytest.raises(SystemExit):
            bridge_module.parse_args(bad)


def test_a_taken_operator_port_stops_the_bridge_before_it_opens_the_robot(bridge_module, monkeypatch):
    import head_control

    def taken(*args):
        raise RuntimeError('operator port 8107 is not free: preview_stream.py?')

    monkeypatch.setattr(head_control, 'bind_operator', taken)
    monkeypatch.setattr(sys, 'argv', ['bridge.py', '--mode', 'follow'])
    monkeypatch.setattr(bridge_module, 'connect', lambda *a, **k: pytest.fail('opened the robot'))
    with pytest.raises(SystemExit, match='operator port 8107'):
        bridge_module.main()


def test_serve_client_never_raises_for_a_client_that_leaves(bridge_module):
    server, client = socket.socketpair()
    robot = bridge_module.Robot(Mini())
    args = bridge_module.parse_args(['--stats', '0'])
    thread = threading.Thread(target=bridge_module.serve_client,
                              args=(robot, server, 'test', lambda image: b'x', args), daemon=True)
    thread.start()
    client.settimeout(3)
    client.sendall(protocol.frame_request())      # a ROS client asks; nothing is pushed first
    protocol.receive(client)
    client.close()
    thread.join(timeout=3)
    assert not thread.is_alive()


class ControlledMini:
    """A fake robot for the whole --mode path: records motion calls, serves white frames."""

    def __init__(self):
        import follow_tags as ft
        self.pose = ft.head_pose(0.0, math.radians(10))
        self.calls = []
        self.media = self

    def get_frame(self):
        time.sleep(0.02)
        return np.full((72, 128, 3), 255, np.uint8)

    def get_current_head_pose(self):
        return self.pose

    def get_current_joint_positions(self):
        return ([0.0] * 7, [0.0, 0.0])

    def enable_motors(self):
        self.calls.append(('enable_motors', {}))

    def disable_motors(self):
        self.calls.append(('disable_motors', {}))

    def set_target(self, head=None, antennas=None, body_yaw=None):
        self.calls.append(('set_target', {'head': head}))

    def goto_target(self, head=None, antennas=None, duration=0.5, method=None, body_yaw=0.0):
        self.calls.append(('goto_target', {'head': head}))


def test_mode_serves_ros_and_the_operator_from_one_camera_and_parks_on_stop(bridge_module):
    import head_control
    mini = ControlledMini()
    args = bridge_module.parse_args(['--mode', 'scan', '--stats', '0'])
    server = socket.create_server(('127.0.0.1', 0))
    operator_sock = head_control.bind_operator(0)
    stop = threading.Event()
    errors = []

    def run():
        try:
            bridge_module.run_controlled(mini, args, server, lambda image: b'jpeg', operator_sock, stop)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    ros = socket.create_connection(server.getsockname())
    ros.settimeout(5)
    operator = socket.create_connection(operator_sock.getsockname())
    operator.settimeout(5)
    try:
        def next_of(sock, kind):
            while True:
                header, payload = protocol.receive(sock)
                if header['type'] == kind:
                    return header, payload

        header, _ = next_of(ros, 'frame')
        assert 'head_pitch' in header and header['head_yaw'] is not None
        ros.sendall(protocol.pack({'type': 'head_cmd', 'pan': 0.5}))      # ignored: no goto for it
        while True:                                                       # operator sees ROS connect
            header, jpeg = next_of(operator, 'frame')
            if header['ros']:
                break
        assert header['mode'] == 'scan' and jpeg[:2] == b'\xff\xd8'
        target = {'type': 'target', 'phrase': 'blue shoe', 'box': [1, 2, 30, 40], 'score': 0.9, 'stamp': 7.0}
        operator.sendall(protocol.pack(target))
        got, _ = next_of(ros, 'target')
        assert got['phrase'] == 'blue shoe' and got['box'] == [1, 2, 30, 40] and got['stamp'] == 7.0
        for _ in range(200):
            header, _ = next_of(operator, 'frame')
            if header['mode'] == 'follow':
                break
        assert header['mode'] == 'follow'
    finally:
        stop.set()
        thread.join(timeout=10)
        ros.close()
        operator.close()
    assert not thread.is_alive() and not errors
    names = [n for n, _ in mini.calls]
    assert names[:2] == ['enable_motors', 'goto_target'] and names[-2:] == ['goto_target', 'disable_motors']
    assert names.count('goto_target') == 2                    # start-up and parking only
