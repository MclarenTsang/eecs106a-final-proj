"""One owner for the Reachy's camera and head: bridge.py --mode runs this.

Tag following, the ROS frame stream and the operator's object-search preview all need the camera,
and following and searching both move the head, so they cannot be separate processes. Here:

  FrameTee          one thread reads mini.media.get_frame(); every reader gets each new frame
                    at most once, with the bridge-clock stamp taken just before the read
  HeadController    the only caller of mini.set_target, in one 50 Hz loop, in one of three modes:
                      follow  keep the head on the TurtleBot's tags (follow_tags.follow's loop)
                      scan    step and stare across the pan range, --scan-dwell at each stop
                      manual  hold an aim that `look` and `nudge` set
  OperatorServer    loopback port 8107: preview frames out, mode/look/nudge/target in
                    (message formats in protocol.py)

The maths, detection and rate limits all come from follow_tags.py, so the head behaves the same
as it does there. No SDK is imported here, so this tests on a laptop.
"""
import collections
import math
import socket
import threading
import time

import cv2
import follow_tags as ft
import numpy as np
import protocol

MODES = ('follow', 'scan', 'manual')
MOVE_WINDOW = 0.4           # s: a frame is "moving" if the command changed this recently
MOVE_EPS = 1e-4             # rad: smaller command changes do not count as moving
PREVIEW_FPS = 6.0
PREVIEW_WIDTH = 960
PREVIEW_QUALITY = 85
D = math.radians


# ---------------------------------------------------------------- shared camera

Frame = collections.namedtuple('Frame', 'seq image stamp arrival')
# stamp: bridge clock (time.time) just before the SDK read that returned the frame
# arrival: time.monotonic() when that read returned


class FrameTee:
    """Reads the camera in one thread and shares each frame with any number of readers."""

    def __init__(self, get_frame, clock=time.time, on_error=None):
        self._get_frame = get_frame
        self._clock = clock
        self._on_error = on_error
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name='frame-tee')
        self.error = None

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)

    def reader(self):
        return Reader(self)

    def _run(self):
        try:
            while not self._stop.is_set():
                stamp = self._clock()           # as close to capture as the SDK lets us get
                image = self._get_frame()
                if image is None:
                    time.sleep(0.005)
                    continue
                arrival = time.monotonic()
                with self._cond:
                    self._seq += 1
                    self._frame = Frame(self._seq, image, stamp, arrival)
                    self._cond.notify_all()
        except Exception as err:        # noqa: BLE001  reported through on_error / .error
            self.error = err
            if self._on_error:
                self._on_error()
        finally:
            self._stop.set()
            with self._cond:
                self._cond.notify_all()


class Reader:
    """One consumer of a FrameTee. Frames are shared: do not modify them."""

    def __init__(self, tee):
        self._tee = tee
        self._seen = 0

    def poll(self):
        """The newest frame this reader has not had, or None. Never blocks."""
        with self._tee._cond:
            return self._take()

    def wait(self, timeout=0.2):
        """Like poll(), but waits up to `timeout` s for a new frame to be stored."""
        tee = self._tee
        with tee._cond:
            tee._cond.wait_for(lambda: tee._stop.is_set() or (
                tee._frame is not None and tee._frame.seq > self._seen), timeout)
            return self._take()

    def _take(self):
        frame = self._tee._frame
        if frame is None or frame.seq <= self._seen:
            return None
        self._seen = frame.seq
        return frame


def _images(reader):
    """get_frame() for follow_tags.FrameWorker: returns as soon as a new frame is stored."""
    def get():
        frame = reader.wait()
        return None if frame is None else frame.image
    return get


# ---------------------------------------------------------------- head control

def scan_stops(lo, hi, step):
    """Pan stops `step` apart, centred in [lo, hi] (a single centre stop if the range is under a step)."""
    n = int((hi - lo) / step + 1e-9) + 1
    first = lo + ((hi - lo) - (n - 1) * step) / 2.0
    return [first + i * step for i in range(n)]


class HeadController:
    """The head's modes and the 50 Hz loop that runs them.

    args is follow_tags.parse_args' namespace; the rate limits, pan range, body following and
    tuning all come from it. tick() is the per-step decision (pure given time and the follower's
    snapshot); run() wraps it in the loop, with the start-up and parking of follow_tags.follow().
    set_mode / look / nudge may be called from other threads.
    """

    def __init__(self, mini, args, frames, mode, scan_step=25.0, scan_dwell=2.5, scan_pitch=None,
                 no_pitch=False, clock=time.monotonic, log=print):
        self.mini, self.args, self.frames = mini, args, frames
        self.start_mode, self.no_pitch, self.scan_dwell = mode, no_pitch, scan_dwell
        self._clock, self._log = clock, log
        self.start_pose = np.array(mini.get_current_head_pose(), dtype=float, copy=True)
        self.start_body = float(mini.get_current_joint_positions()[0][0])
        self.body_on = not args.no_body
        self.yaw_limit = D(args.yaw_limit)
        self.pan_lo, self.pan_hi = ft.pan_range(self.start_body, D(args.pan_limit),
                                                self.yaw_limit, self.body_on)
        self.pitch_min, self.pitch_max = D(args.pitch_min), D(args.pitch_max)
        self.neutral_pitch = ft.clamp(D(args.start_pitch), self.pitch_min, self.pitch_max)
        self.scan_pitch = (self.neutral_pitch if scan_pitch is None
                           else ft.clamp(D(scan_pitch), self.pitch_min, self.pitch_max))
        self.stops = scan_stops(self.pan_lo, self.pan_hi, D(scan_step))
        self.history = ft.PoseHistory()
        self._lock = threading.Lock()
        self.pan_cmd, self.pitch_cmd, self.body_cmd = self.start_body, self.neutral_pitch, self.start_body
        self._last = None               # time of the previous tick
        self._cmd = None                # (head yaw, pitch, body) sent by the previous tick
        self._changes = collections.deque(maxlen=500)   # tick times at which the command changed
        self._seen_seq = 0              # newest detection number seen by tick()
        self._aimed = -math.inf         # when the mode or the manual aim last changed
        self.home = None                # goal (pan, pitch) at the follower's last tag sighting
        self._enter(mode)

    # -- modes

    def _enter(self, mode):
        """Switch to `mode` (lock held). Nothing jumps: every mode starts from the current command."""
        self.mode = mode
        self._aimed = self._clock()
        self.bias = [0.0, 0.0]
        self.goal = [self.pan_cmd, self.pitch_cmd]
        if mode == 'follow':            # as at start-up: hold, then sweep from here
            if self.home is not None:
                # The TurtleBot has not been sent anywhere while the head was away, so it is
                # where the follower last saw it: go back there and sweep around that.
                self.goal = list(self.home)
            if self.no_pitch:
                self.goal[1] = self.neutral_pitch
            self.last_seen, self.seen_ever = self._clock(), False
            self.last_seq = self._seen_seq      # detections from before now do not count
            self.sweep_center = self.goal[0]
        elif mode == 'scan':
            self.stop_idx = min(range(len(self.stops)), key=lambda i: abs(self.stops[i] - self.pan_cmd))
            self.stop_dir = 1 if self.stop_idx < len(self.stops) - 1 else -1
            self.reached_at = None
        else:
            self.aim = [self.pan_cmd, self.pitch_cmd]
        self._log(f'head mode: {mode}')

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f'unknown mode {mode!r}')
        with self._lock:
            if mode != self.mode or mode == 'manual':   # manual again means "hold here"
                self._enter(mode)

    def look(self, pan, pitch):
        """Go to manual and aim at pan (base frame) and pitch, clamped to the limits."""
        if not (math.isfinite(pan) and math.isfinite(pitch)):
            raise ValueError('pan and pitch must be finite')
        with self._lock:
            if self.mode != 'manual':
                self._enter('manual')
            self._aimed = self._clock()
            self.aim = [ft.clamp(pan, self.pan_lo, self.pan_hi),
                        ft.clamp(pitch, self.pitch_min, self.pitch_max)]

    def nudge(self, dpan, dpitch):
        """Go to manual (if not there) and move the aim by this much, clamped to the limits."""
        if not (math.isfinite(dpan) and math.isfinite(dpitch)):
            raise ValueError('pan and pitch must be finite')
        with self._lock:
            if self.mode != 'manual':
                self._enter('manual')
            self._aimed = self._clock()
            self.aim = [ft.clamp(self.aim[0] + dpan, self.pan_lo, self.pan_hi),
                        ft.clamp(self.aim[1] + dpitch, self.pitch_min, self.pitch_max)]

    # -- one step

    def tick(self, now, snap):
        """One control step at monotonic time `now` with the follower's Snapshot.

        Returns (head yaw, pitch, body) to command. Every mode only sets the goal; the rate
        limits, pan range and body following below are shared, so a mode switch cannot jump.
        """
        a = self.args
        with self._lock:
            dt = 0.0 if self._last is None else min(now - self._last, ft.MAX_DT)
            self._last = now
            det = snap.detection
            self._seen_seq = det.seq if det is not None else 0
            if self.mode == 'follow':
                self._follow(now, det)
            elif self.mode == 'scan':
                self._scan(now)
            else:
                self.goal[:] = self.aim

            self.pan_cmd = ft.clamp(ft.rate_limit_step(self.pan_cmd, self.goal[0],
                                                       D(a.max_yaw_speed), dt),
                                    self.pan_lo, self.pan_hi)
            self.pitch_cmd = ft.clamp(ft.rate_limit_step(self.pitch_cmd, self.goal[1],
                                                         D(a.max_pitch_speed), dt),
                                      self.pitch_min, self.pitch_max)
            if self.body_on:
                self.body_cmd = ft.clamp(ft.rate_limit_step(self.body_cmd, self.pan_cmd,
                                                            D(a.max_body_speed), dt),
                                         self.pan_lo, self.pan_hi)
            head_yaw, self.pitch_cmd = ft.limit_command(self.pan_cmd, self.pitch_cmd, self.body_cmd,
                                                        self.yaw_limit, self.pitch_min, self.pitch_max)
            cmd = (head_yaw, self.pitch_cmd, self.body_cmd)
            if self._cmd is not None and max(abs(x - y) for x, y in zip(cmd, self._cmd)) > MOVE_EPS:
                self._changes.append(now)
            self._cmd = cmd
            if (self.mode == 'scan' and self.reached_at is None
                    and abs(self.pan_cmd - self.goal[0]) < 1e-6
                    and abs(self.pitch_cmd - self.goal[1]) < 1e-6):
                self.reached_at = now           # the dwell counts from here
            return cmd

    def _follow(self, now, det):
        """follow_tags.follow()'s tracking, hold and sweep, for the goal."""
        a, goal, bias = self.args, self.goal, self.bias
        if det is not None and det.seq != self.last_seq:
            self.last_seq = det.seq
            self.last_seen = det.stamp
            self.seen_ever = True
            if all(math.isfinite(x) for x in (det.offset_yaw, det.offset_pitch)):
                goal[0], bias[0] = ft.track_update(goal[0], bias[0], det.target_yaw, det.offset_yaw,
                                                   a.smooth, D(a.deadband), a.bias_gain,
                                                   D(a.bias_limit))
                if not self.no_pitch:
                    goal[1], bias[1] = ft.track_update(goal[1], bias[1], det.target_pitch,
                                                       det.offset_pitch, a.smooth, D(a.deadband),
                                                       a.bias_gain, D(a.bias_limit))
                goal[0] = ft.clamp(goal[0], self.pan_lo, self.pan_hi)
                goal[1] = ft.clamp(goal[1], self.pitch_min, self.pitch_max)
                self.sweep_center = goal[0]
                self.home = (goal[0], goal[1])
        state, sweep_t = ft.lost_state(now - self.last_seen, a.hold)
        if state == 'searching':
            bias[0] = bias[1] = 0.0
            goal[0] = ft.sweep_yaw(self.sweep_center, sweep_t, D(ft.SWEEP_AMPLITUDE_DEG),
                                   ft.SWEEP_PERIOD_S, self.pan_lo, self.pan_hi)

    def _scan(self, now):
        """Go to the current stop; once the command is there and the dwell is up, go to the next."""
        if self.reached_at is not None and now - self.reached_at >= self.scan_dwell:
            nxt = self.stop_idx + self.stop_dir
            if not 0 <= nxt < len(self.stops):
                self.stop_dir = -self.stop_dir
                nxt = self.stop_idx + self.stop_dir
            if 0 <= nxt < len(self.stops):          # a single stop just stays
                self.stop_idx = nxt
            self.reached_at = None
        self.goal[:] = [self.stops[self.stop_idx], self.scan_pitch]

    # -- who is looking at what

    def exposure_pose(self, arrival):
        """Measured (yaw, pitch) when the frame that arrived at monotonic `arrival` was exposed."""
        return self.history.at(arrival - self.args.latency)

    def moving_at(self, t):
        """True if a frame that arrived at monotonic time t is not a still view of the current aim:
        the command changed in the MOVE_WINDOW seconds before it, or the mode or the manual aim
        has changed since (or just before) it, so the head had not started for the new aim yet."""
        with self._lock:
            return t - MOVE_WINDOW < self._aimed or any(t - MOVE_WINDOW < c <= t for c in self._changes)

    # -- the loop

    def run(self, stop):
        """Enable the motors, run the loop until `stop` is set (or --duration passes), then park."""
        a, mini = self.args, self.mini
        dry = a.dry_run
        print(f'start head yaw {math.degrees(ft.pose_yaw_pitch(self.start_pose)[0]):.1f} pitch '
              f'{math.degrees(ft.pose_yaw_pitch(self.start_pose)[1]):.1f} deg, body yaw '
              f'{math.degrees(self.start_body):.1f} deg, mode {self.mode}'
              + ('  [dry-run: no motor commands]' if dry else '')
              + ('' if self.body_on else '  [head only: body stays put]'))
        worker = None
        try:
            if not dry:
                mini.enable_motors()
                mini.goto_target(head=ft.head_pose(self.start_body, self.neutral_pitch),
                                 duration=2.0, body_yaw=None)
            self.history.add(time.monotonic(), *ft.pose_yaw_pitch(mini.get_current_head_pose()))
            worker = ft.FrameWorker(_images(self.frames), self.history.at, ft.TagDetector(a.dict),
                                    a.ids, a.hfov, a.latency, a.detect_scale, a.roi_scale)
            worker.start()
            with self._lock:
                self._enter(self.mode)          # start-up took seconds: hold from now
            t_start = next_tick = time.monotonic()
            while not stop.is_set() and not worker.stop_event.is_set():
                now = time.monotonic()
                if a.duration > 0 and now - t_start >= a.duration:
                    break
                self.history.add(now, *ft.pose_yaw_pitch(mini.get_current_head_pose()))
                head_yaw, pitch, body = self.tick(now, worker.snapshot())
                if not dry:
                    mini.set_target(head=ft.head_pose(head_yaw, pitch),
                                    body_yaw=float(body) if self.body_on else None)
                next_tick += 1.0 / ft.LOOP_HZ
                time.sleep(max(0.0, next_tick - time.monotonic()))
                if next_tick < time.monotonic() - ft.MAX_DT:    # fell behind: do not burst
                    next_tick = time.monotonic()
            if worker.error is not None:
                raise RuntimeError(f'camera thread failed: {worker.error!r}') from worker.error
        finally:
            if worker is not None:
                worker.stop_event.set()
                worker.join(timeout=1.0)
            if not dry:
                try:
                    mini.goto_target(head=self.start_pose, duration=3.0,
                                     body_yaw=self.start_body if self.body_on else None)
                finally:
                    mini.disable_motors()


class IgnoreHeadCmd:
    """Stands in for the robot in pipeline.serve: the controller owns the head, so ROS's head_cmd is dropped."""

    def __init__(self, log=print):
        self._log = log
        self._warned = False

    def head_cmd(self, pan):
        if not self._warned:
            self._warned = True
            self._log('ignoring head_cmd from ROS: the head controller (--mode) owns the head')


# ---------------------------------------------------------------- operator port

def bind_operator(port=protocol.OPERATOR_PORT):
    """Listen on loopback for the operator. Raises RuntimeError, saying why, if the port is taken."""
    try:
        return socket.create_server(('127.0.0.1', port))
    except OSError as err:
        raise RuntimeError(f'operator port {port} is not free ({err}). Is preview_stream.py '
                           f'(or another bridge) still running? Stop it and start again.') from err


def preview_jpeg(image, max_width=PREVIEW_WIDTH, quality=PREVIEW_QUALITY):
    """JPEG bytes of image, shrunk to at most max_width px wide; None if OpenCV refuses it."""
    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(image, (max_width, round(max_width * h / w)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return jpeg.tobytes() if ok else None


class OperatorServer:
    """Serves the operator on a listening socket: one client at a time, frames out, messages in.

    frames is a FrameTee Reader, relay a pipeline.Relay (the way to the ROS client). When the
    operator leaves, the controller goes back to the mode it started in.
    """

    def __init__(self, sock, controller, frames, relay, fps=PREVIEW_FPS, log=print):
        self.sock, self.controller, self.frames, self.relay = sock, controller, frames, relay
        self.fps, self.log = fps, log
        self._conn = None

    def start(self):
        threading.Thread(target=self._accept, daemon=True, name='operator-accept').start()

    def close(self):
        for sock in (self.sock, self._conn):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)     # wakes a blocked accept/recv on Linux
                except OSError:
                    pass
                sock.close()

    def _accept(self):
        while True:
            try:
                conn, addr = self.sock.accept()
            except OSError:
                return
            if self._conn is not None:
                self.log(f'operator: refused {addr}, a client is already connected')
                conn.close()
                continue
            self._conn = conn
            self.log(f'operator connected: {addr}')
            threading.Thread(target=self._session, args=(conn,), daemon=True,
                             name='operator-session').start()

    def _session(self, conn):
        done = threading.Event()
        threading.Thread(target=self._stream, args=(conn, done), daemon=True,
                         name='operator-stream').start()
        try:
            while True:
                try:
                    msg, _ = protocol.receive(conn)
                except (ValueError, KeyError, TypeError) as err:    # bad JSON or no "bytes"
                    self.log(f'operator: ignored a malformed message ({err!r})')
                    continue
                self._handle(msg)
        except OSError:                 # includes ConnectionError: the operator left
            pass
        finally:
            done.set()
            conn.close()
            self.controller.set_mode(self.controller.start_mode)
            self._conn = None
            self.log('operator disconnected')

    def _handle(self, msg):
        kind, c = msg.get('type'), self.controller
        try:
            if kind == 'mode':
                c.set_mode(msg['mode'])
            elif kind == 'look':
                c.look(float(msg['pan']), float(msg['pitch']))
            elif kind == 'nudge':
                c.nudge(float(msg['pan']), float(msg['pitch']))
            elif kind == 'target':
                sent = self.relay.send(msg)
                self.log(f'operator target {msg.get("phrase")!r}: '
                         + ('sent to ROS' if sent else 'dropped, no ROS client'))
                c.set_mode('follow')
            else:
                self.log(f'operator: ignored message type {kind!r}')
        except (KeyError, TypeError, ValueError) as err:
            self.log(f'operator: ignored a bad {kind!r} message ({err!r})')

    def _stream(self, conn, done):
        """Send the newest frame about `fps` times a second until the session ends."""
        last = 0.0
        try:
            while not done.wait(max(0.0, last + 1.0 / self.fps - time.monotonic())):
                frame = self.frames.poll()
                if frame is None:
                    done.wait(0.01)
                    continue
                last = time.monotonic()
                jpeg = preview_jpeg(frame.image)
                if jpeg is None:
                    continue
                pose = self.controller.exposure_pose(frame.arrival)
                h, w = frame.image.shape[:2]
                conn.sendall(protocol.pack({
                    'type': 'frame', 'seq': frame.seq, 'stamp': frame.stamp,
                    'head_yaw': pose[0] if pose else None, 'head_pitch': pose[1] if pose else None,
                    'mode': self.controller.mode, 'moving': self.controller.moving_at(frame.arrival),
                    'width': w, 'height': h, 'ros': self.relay.connected}, jpeg))
        except Exception as err:        # noqa: BLE001  end the session; the operator reconnects
            if not done.is_set():
                self.log(f'operator stream stopped: {err!r}')
            conn.close()
