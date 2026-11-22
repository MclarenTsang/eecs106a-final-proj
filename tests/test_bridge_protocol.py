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
