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

Audio has its own port, AUDIO_PORT, so sound never waits behind camera frames (audio_link.py):

    bridge -> laptop  {"type": "audio", "rate": 16000, "speaking": <bool>, "bytes": n}
                      followed by n bytes of mono 16-bit little-endian PCM from Reachy's mics,
                      about every AUDIO_CHUNK s. "speaking": Reachy's speaker is playing (or
                      just stopped), so what the mics hear is mostly itself.
                      {"type": "played", "id": <echoed>}   a say message has finished playing
    laptop -> bridge  {"type": "say", "id": <any>, "rate": <Hz>, "bytes": n}
                      followed by n bytes of mono 16-bit little-endian PCM to play on the speaker
                      {"type": "hush", "bytes": 0}   stop playing now

Frame stamps are in the BRIDGE's clock, which on the robot ran about 7.5 s behind
the laptop's (2026-11-22). Use ClockSync to turn them into the receiver's clock.
"""
import json
import struct
import time
from collections import deque

PORT = 8106
AUDIO_PORT = 8107           # microphone and speaker (audio_link.py)
AUDIO_RATE = 16000          # Hz, what Reachy's mic array records and Whisper wants
AUDIO_CHUNK = 0.1           # s of sound per audio message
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


def say_request(pcm, rate=AUDIO_RATE, id=0):
    """A say message: play `pcm` (mono 16-bit little-endian bytes at `rate` Hz) on Reachy."""
    return pack({'type': 'say', 'id': id, 'rate': int(rate)}, pcm)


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
