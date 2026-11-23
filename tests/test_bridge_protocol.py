import socket

import protocol


def test_messages_survive_a_socket_round_trip():
    a, b = socket.socketpair()
    try:
        jpeg = bytes(range(256)) * 16
        a.sendall(protocol.pack({'type': 'frame', 'stamp': 12.5, 'head_yaw': 0.3}, jpeg))
        a.sendall(protocol.pack({'type': 'head_cmd', 'pan': -0.7}))
        header, payload = protocol.receive(b)
        assert header == {'type': 'frame', 'stamp': 12.5, 'head_yaw': 0.3, 'bytes': len(jpeg)}
        assert payload == jpeg
        header, payload = protocol.receive(b)
        assert header['pan'] == -0.7 and payload == b''
    finally:
        a.close()
        b.close()


def test_protocol_copy_matches():
    # eye_bringup has its own copy of protocol.py, make sure nobody edits just one
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    original = (root / 'reachy_bridge' / 'protocol.py').read_bytes()
    copy = (root / 'src' / 'eye_bringup' / 'eye_bringup' / 'protocol.py').read_bytes()
    assert copy == original, 'copy reachy_bridge/protocol.py into src/eye_bringup/eye_bringup/'
