"""Wire format between the Reachy bridge (Python 3.11+) and ROS (Python 3.10).

Standard library only, so both sides can import this one file.

Every message is:   4-byte big-endian header length | JSON header | payload bytes
The header says how long the payload is in its "bytes" field (0 if there is none).

    bridge -> ROS   {"type": "frame", "stamp": <unix seconds at capture>, "head_yaw": <rad>, "bytes": n}
                    followed by n bytes of JPEG
    ROS -> bridge   {"type": "next_frame", "bytes": 0}     the bridge sends one frame per request
    ROS -> bridge   {"type": "head_cmd", "pan": <rad, relative to the base facing>, "bytes": 0}
"""
import json
import struct

PORT = 8106


def pack(header, payload=b''):
    head = json.dumps(dict(header, bytes=len(payload))).encode()
    return struct.pack('>I', len(head)) + head + payload


def read_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('socket closed')
        buf += chunk
    return bytes(buf)


def receive(sock):
    """Block until one whole message has arrived. Returns (header, payload)."""
    (n,) = struct.unpack('>I', read_exact(sock, 4))
    header = json.loads(read_exact(sock, n))
    return header, read_exact(sock, header['bytes'])
