"""The bridge's frame loop: grab, encode and send in separate threads. No SDK or OpenCV here.

    serve(robot, conn, encode, workers=2)

`robot` needs get_frame() (an image, or None if none is ready), head_yaw() (rad)
and head_cmd(pan). `encode(image)` returns JPEG bytes. bridge.py passes the real
Reachy and cv2; the tests pass fakes.

Why threads: the first bridge did everything in one loop per frame (grab, JPEG
encode, read the head pose, send) and managed about 4 frames per second on the
robot. Now:

  grab thread      get_frame() as fast as the camera gives frames; keeps only the newest
  yaw thread       reads the head pose 20 times a second, so a slow read never holds a frame
  encode threads   each takes the newest frame nobody has taken, encodes it and sends it.
                   cv2.imencode releases the GIL, so two of them encode two frames at once
                   on the robot's 4 cores
  command thread   head commands and clock-sync replies

With `frames` (a head_control.Reader) the head controller owns the camera and the head:
frames, their stamps and the measured head pose at their exposure come from it instead
of the grab and yaw threads, and the header gains head_pitch.

A frame that finishes encoding after a newer one has been sent is dropped, so the
viewer never goes backwards.

Once the client sends next_frame, each frame needs one request (see protocol.py). The
encoders wait for a request before taking a frame, so what goes out is fresh and
nothing piles up in the socket. Nothing is sent before the first request; clients that
never ask get every frame pushed after a few seconds. Every `stats_period` seconds serve()
prints how long each stage takes, which shows where the time goes on the real robot.
"""
import socket
import threading
import time
from collections import defaultdict

import protocol

YAW_PERIOD = 0.05                  # s between head pose reads


class Stats:
    """Thread-safe timings and counts, reported and reset every period."""

    def __init__(self):
        self._lock = threading.Lock()
        self._reset()

    def _reset(self):
        self.seconds = defaultdict(float)
        self.counts = defaultdict(int)
        self.since = time.monotonic()

    def time(self, name, seconds):
        with self._lock:
            self.seconds[name] += seconds
            self.counts[name] += 1

    def count(self, name):
        with self._lock:
            self.counts[name] += 1

    def report(self):
        """One line, e.g. 'sent 14.8 fps (dropped 0.2) | grab 31 ms, encode 120 ms, send 9 ms'."""
        with self._lock:
            elapsed = max(time.monotonic() - self.since, 1e-9)
            seconds, counts = dict(self.seconds), dict(self.counts)
            self._reset()
        rate = counts.get('sent', 0) / elapsed
        dropped = counts.get('dropped', 0) / elapsed
        stages = ', '.join(f'{name} {1000 * seconds[name] / counts[name]:.0f} ms'
                           for name in ('grab', 'yaw', 'encode', 'send') if counts.get(name))
        return f'sent {rate:.1f} fps (dropped {dropped:.1f}) | {stages or "no frames"}'


class LatestFrame:
    """Holds only the newest frame. Each frame is handed to one encoder at most."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None              # (seq, image, stamp, yaw, extra header fields)
        self._seq = 0
        self._taken = 0

    def put(self, image, stamp, yaw, extra=None):
        with self._cond:
            self._seq += 1
            self._item = (self._seq, image, stamp, yaw, extra or {})
            self._cond.notify()

    def take(self, stop, timeout=0.2):
        """The newest frame no one has taken yet, or None if `stop` is set or none came in time."""
        with self._cond:
            fresh = self._cond.wait_for(
                lambda: stop.is_set() or (self._item is not None and self._item[0] > self._taken),
                timeout)
            if stop.is_set() or not fresh:
                return None
            self._taken = self._item[0]
            return self._item


class Sender:
    """Serialises everything written to the socket, and drops frames that would go backwards.

    Also counts the client's frame requests: `credits` is the number of frames the client still
    wants. A new client gets nothing until its first next_frame. If none comes in `push_after` s
    it's an old client that never asks, and `credits` goes to None (push mode: send everything).

    Waiting matters: the client asks for one frame per frame it gets, so any frame pushed
    before its first request stays in the pipe for good and adds lag that never drains.
    """

    def __init__(self, conn, push_after=3.0):
        self.conn = conn
        self._lock = threading.Lock()
        self.last_seq = 0
        self._credit = threading.Condition()
        self.credits = 0
        self._asked = False
        self._push_at = time.monotonic() + push_after

    def grant(self):
        """The client asked for one more frame."""
        with self._credit:
            self._asked = True
            self.credits = (self.credits or 0) + 1
            self._credit.notify()

    def _ready(self, stop):
        if not self._asked and self.credits == 0 and time.monotonic() >= self._push_at:
            self.credits = None
        return stop.is_set() or self.credits is None or self.credits > 0

    def reserve(self, stop, timeout=0.2):
        """Take one request before encoding a frame. Always True in push mode."""
        with self._credit:
            ok = self._credit.wait_for(lambda: self._ready(stop), timeout)
            if stop.is_set() or not ok:
                return False
            if self.credits is not None:
                self.credits -= 1
            return True

    def unreserve(self):
        """Give a request back when its frame was not sent."""
        with self._credit:
            if self.credits is not None:
                self.credits += 1
                self._credit.notify()

    def frame(self, seq, header, payload):
        """Send a frame unless a newer one already went. Returns True if sent."""
        with self._lock:
            if seq <= self.last_seq:
                return False
            self.conn.sendall(protocol.pack(dict(header, seq=seq), payload))
            self.last_seq = seq
            return True

    def control(self, header):
        with self._lock:
            self.conn.sendall(protocol.pack(header))


class Relay:
    """Reaches the client serve() is serving now, so the bridge can pass a message on to it."""

    def __init__(self):
        self.sender = None

    @property
    def connected(self):
        return self.sender is not None

    def send(self, header):
        """Send a control message to the client. False if none is connected or it just left."""
        sender = self.sender
        if sender is None:
            return False
        try:
            sender.control(header)
        except OSError:
            return False
        return True


def serve(robot, conn, encode, workers=2, stats_period=5.0, clock=time.time, log=print,
          push_after=3.0, frames=None, pose_at=None, relay=None):
    """Stream frames to one client until it disconnects. Raises ConnectionError when it does.

    frames/pose_at: see the top. pose_at(arrival) -> (yaw, pitch) or None, arrival being the
    frame's time.monotonic() reading. relay is set to this client while it is served.
    """
    stop = threading.Event()
    errors = []
    latest = LatestFrame()
    sender = Sender(conn, push_after)
    if relay is not None:
        relay.sender = sender
    stats = Stats()
    yaw = [None]

    def guarded(fn):
        def run():
            try:
                fn()
            except Exception as err:        # noqa: BLE001  any failure ends this client
                errors.append(err)
            finally:
                stop.set()
        return run

    def grab():
        while not stop.is_set():
            if frames is not None:
                frame = frames.poll()
                if frame is None:
                    time.sleep(0.005)
                    continue
                pose = pose_at(frame.arrival) or (None, None)
                latest.put(frame.image, frame.stamp, pose[0], {'head_pitch': pose[1]})
                continue
            # Stamped just before the read, as close to capture as the SDK lets us get.
            t = clock()
            start = time.monotonic()
            image = robot.get_frame()
            if image is None:
                time.sleep(0.005)
                continue
            stats.time('grab', time.monotonic() - start)
            latest.put(image, t, yaw[0])

    def poll_yaw():
        while not stop.is_set():
            start = time.monotonic()
            yaw[0] = float(robot.head_yaw())
            stats.time('yaw', time.monotonic() - start)
            stop.wait(YAW_PERIOD)

    def encode_and_send():
        while not stop.is_set():
            if not sender.reserve(stop):
                continue
            item = latest.take(stop)
            if item is None:
                sender.unreserve()
                continue
            seq, image, stamp, head_yaw, extra = item
            start = time.monotonic()
            jpeg = encode(image)
            stats.time('encode', time.monotonic() - start)
            if jpeg is None:
                sender.unreserve()
                continue
            start = time.monotonic()
            if sender.frame(seq, {'type': 'frame', 'stamp': stamp, 'head_yaw': head_yaw, **extra}, jpeg):
                stats.time('send', time.monotonic() - start)
                stats.count('sent')
            else:
                sender.unreserve()
                stats.count('dropped')

    def listen():
        while not stop.is_set():
            header, _ = protocol.receive(conn)
            if header['type'] == 'head_cmd':
                robot.head_cmd(header['pan'])
            elif header['type'] == 'next_frame':
                sender.grant()
            elif header['type'] == 'sync_req':
                sender.control({'type': 'sync_rep', 't0': header['t0'], 't1': clock()})

    threads = [threading.Thread(target=guarded(fn), daemon=True, name=name)
               for name, fn in [('grab', grab)] + ([] if frames is not None else [('yaw', poll_yaw)])
               + [(f'encode{i}', encode_and_send) for i in range(max(1, workers))]]
    # The listener blocks in recv(); it ends when the caller closes the socket.
    listener = threading.Thread(target=guarded(listen), daemon=True, name='listen')
    for thread in threads + [listener]:
        thread.start()

    period = stats_period if stats_period and stats_period > 0 else None
    while not stop.wait(period if period else 0.5):
        if period:
            log(stats.report())
    if relay is not None:
        relay.sender = None
    for thread in threads:
        thread.join(timeout=2.0)

    err = errors[0] if errors else None
    if isinstance(err, (ConnectionError, OSError, socket.timeout)) or err is None:
        raise ConnectionError(f'client gone: {err}')
    raise err
