"""Wire format between the Reachy bridge (Python 3.11+) and ROS (Python 3.10).

Standard library only, so both sides can import this one file.

Every message is:   4-byte big-endian header length | JSON header | payload bytes
The header says how long the payload is in its "bytes" field (0 if there is none).

    bridge -> ROS   {"type": "frame", "stamp": <bridge clock, unix s, at capture>, "head_yaw": <rad>,
                     "seq": <frame number>, "bytes": n}  followed by n bytes of JPEG
                    {"type": "sync_rep", "t0": <echoed>, "t1": <bridge clock when the request came>}
    ROS -> bridge   {"type": "head_cmd", "pan": <rad, relative to the base facing>, "bytes": 0}
                    {"type": "sync_req", "t0": <our clock when sent>, "bytes": 0}
                    {"type": "next_frame", "bytes": 0}   one more frame, please

A client that sends next_frame gets one frame per request (FRAMES_IN_FLIGHT at a time).
Without it the bridge pushes every frame, and on slow Wi-Fi they queue up in the socket
buffers: frames arrived ~1-2 s late, and clock-sync replies stuck behind them threw the
offset off by about half that. The bridge sends nothing until the first next_frame, or frames
pushed before it would stay in flight for good. Clients that never send next_frame get pushed
frames after a few seconds.

Frame stamps are in the BRIDGE's clock, which on the robot ran about 7.5 s behind
the laptop's (2026-11-22). Use ClockSync to turn them into the receiver's clock.

When the bridge runs with --mode (head_control.py), the on-robot head controller owns the
head and the camera, and two things change on this port:

    bridge -> ROS   frame headers also carry "head_pitch": <rad>; "head_yaw" and "head_pitch" are
                    the measured head pose at that frame's exposure
                    the operator's target message, forwarded unchanged (see below)
    ROS -> bridge   head_cmd is ignored

Operator port (OPERATOR_PORT, only with --mode). The bridge listens on 127.0.0.1 on the robot
(the laptop reaches it through an SSH tunnel), one client at a time, same framing as above.

    bridge -> operator, about 6 per second, followed by n bytes of JPEG at most 960 px wide:
        {"type": "frame", "seq": n, "stamp": <bridge clock>, "head_yaw": <rad>, "head_pitch": <rad>,
         "mode": "follow"|"scan"|"manual", "moving": bool, "width": W, "height": H,
         "ros": bool, "bytes": n}
      width/height are the full-resolution frame the JPEG was made from. moving is true if the
      head command changed in the 0.4 s before the frame was read, or the mode or aim has
      changed since, so moving: false is a still frame of the current aim. ros is true while a
      ROS client is connected on PORT.
    operator -> bridge (no payload):
        {"type": "mode", "mode": "follow"|"scan"|"manual"}   manual holds the current aim
        {"type": "look", "pan": <rad>, "pitch": <rad>}       manual, aimed there (clamped)
        {"type": "nudge", "pan": <drad>, "pitch": <drad>}    manual, aim moved by this much
        {"type": "target", "phrase": str, "box": [x1, y1, x2, y2], "score": float,
         "stamp": <bridge clock>}
      target is the isolated object: box is in full-resolution pixels of the frame with that
      stamp. The bridge sends it unchanged to the ROS client (dropped if none is connected) and
      switches to follow. Unknown or malformed messages are ignored. When the operator leaves,
      the bridge returns to the mode it started in.
"""
import json
import struct
import time
from collections import deque

PORT = 8106
OPERATOR_PORT = 8107
FRAMES_IN_FLIGHT = 2        # requests a client keeps outstanding: ~12 fps over Wi-Fi, ~0.1 s old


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


def sync_request(now=None):
    """A sync_req message stamped with our clock now."""
    return pack({'type': 'sync_req', 't0': time.time() if now is None else now})


def frame_request():
    """A next_frame message: the bridge sends one more frame."""
    return pack({'type': 'next_frame'})


class ClockSync:
    """How far the bridge's clock is from ours, measured the way NTP does it.

    Send sync_request() now and then. For each sync_rep, call
    add(t0, t1, t2) with t2 = our clock when the reply arrived. Then

        offset = bridge clock - our clock
        our_time = sync.to_local(frame_stamp)

    Each exchange pins the offset to within half its round trip, so the
    estimate uses the quickest of the last `keep` exchanges. Keeping only
    recent ones follows slow drift between the two clocks.
    """

    def __init__(self, keep=30):
        self._samples = deque(maxlen=keep)      # (round trip, offset)

    def add(self, t0, t1, t2):
        """t0 request sent (ours), t1 request handled (bridge's), t2 reply received (ours)."""
        rtt = t2 - t0
        if rtt < 0:
            return                              # our clock jumped; ignore this one
        self._samples.append((rtt, t1 - 0.5 * (t0 + t2)))

    @property
    def ready(self):
        return bool(self._samples)

    def _best(self):
        if not self._samples:
            raise ValueError('no sync replies yet')
        return min(self._samples)

    @property
    def offset(self):
        """Bridge clock minus our clock, in seconds."""
        return self._best()[1]

    @property
    def uncertainty(self):
        """Half the round trip of the exchange the offset comes from: the worst it can be off by."""
        return 0.5 * self._best()[0]

    def to_local(self, bridge_time):
        """A bridge timestamp in our clock."""
        return bridge_time - self.offset
