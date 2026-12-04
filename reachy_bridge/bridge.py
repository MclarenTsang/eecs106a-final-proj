"""Reachy Mini side of the bridge. Runs in its own Python 3.11+ environment, not in ROS.

    python bridge.py                                # on the robot itself (over SSH)
    python bridge.py --reachy-ip <robot-ip>         # on a laptop: needs the camera extra, see README
    REACHY_IP=<robot-ip> python bridge.py           # same, from the environment

SKELETON for workstream A. Connecting, reading the head pose and streaming the
camera work against the robot (daemon 1.3.0, SDK 1.3.0). Combined turns
have not been run on it.

The frame loop itself is in pipeline.py: grabbing, encoding and sending run in
separate threads, and a stats line every few seconds shows where the time goes.

    python bridge.py --encoders 3 --stats 2       # more encode threads, report every 2 s
    python bridge.py --scale 0.5                  # 640x360: faster, but tags get smaller

    python bridge.py --mode follow                # the head follows tags; also serves the operator
                                                  # preview on port 8107, see head_control.py

Without --mode the bridge only streams frames and obeys head_cmd from ROS. With it, head_control.py
owns the camera and the head, so follow_tags.py and preview_stream.py must not run next to it.
Any follow_tags.py flag (--ids, --hfov, --no-body ...) is accepted too.

The SDK version must match the robot's daemon version (see requirements.txt).
Read the robot's version from http://<robot-ip>:8000/api/daemon/status.

Why a separate process: ROS 2 Humble is tied to Python 3.10 and the Reachy
Mini SDK needs a newer Python. They talk over a local TCP socket instead
(see protocol.py).
"""
import argparse
import contextlib
import inspect
import json
import math
import os
import signal
import socket
import sys
import threading

import cv2
import numpy as np
import pipeline
import protocol
from reachy_mini import ReachyMini

JPEG_QUALITY = 85
ZENOH_PORT = 7447   # SDK 1.3.0 talks to the daemon over zenoh on this port


@contextlib.contextmanager
def _zenoh_peer_endpoint(ip):
    """While open, make the SDK's zenoh peer connect straight to ip.

    SDK 1.3.0 has no host argument: in network mode it finds the robot by multicast,
    which fails on some laptops and networks. Patching the config only while
    ReachyMini() is built keeps the change local to this process and this call.
    """
    import zenoh
    descriptor = inspect.getattr_static(zenoh.Config, 'from_json5')   # restored exactly afterwards
    from_json5 = zenoh.Config.from_json5

    def with_endpoint(text):
        cfg = json.loads(text)
        if cfg.get('mode') == 'peer':
            cfg.setdefault('connect', {})['endpoints'] = [f'tcp/{ip}:{ZENOH_PORT}']
        return from_json5(json.dumps(cfg))

    zenoh.Config.from_json5 = staticmethod(with_endpoint)
    try:
        yield
    finally:
        zenoh.Config.from_json5 = descriptor


def connect(ip=None, **kwargs):
    """Open a ReachyMini at ip over the network, or with the SDK's defaults if ip is None.

    The defaults suit running on the robot itself (the local daemon, camera read locally).
    From a laptop the defaults mean multicast discovery, so pass ip there.
    """
    if ip is None:
        return ReachyMini(**kwargs)
    if 'host' in inspect.signature(ReachyMini.__init__).parameters:   # newer SDKs
        return ReachyMini(host=ip, connection_mode='network', **kwargs)
    with _zenoh_peer_endpoint(ip):                                    # SDK 1.3.0
        return ReachyMini(connection_mode='network', **kwargs)


def head_yaw(mini):
    """Head yaw in rad, from the 4x4 head pose."""
    T = np.asarray(mini.get_current_head_pose())
    return float(np.arctan2(T[1, 0], T[0, 0]))


class Robot:
    """What pipeline.serve() needs from the Reachy, on top of the SDK."""

    def __init__(self, mini):
        self.mini = mini
        # Capture the deployed viewing pose once, before accepting commands. Pan is
        # absolute in the base frame; pitch, roll and position stay at this baseline.
        self.baseline = np.array(mini.get_current_head_pose(), dtype=float, copy=True)
        self.baseline_yaw = float(np.arctan2(self.baseline[1, 0], self.baseline[0, 0]))

    def get_frame(self):
        return self.mini.media.get_frame()           # BGR numpy array, or None if none is ready

    def head_yaw(self):
        return head_yaw(self.mini)

    def head_cmd(self, pan):
        if not math.isfinite(pan):
            return
        pan = max(-math.radians(155), min(math.radians(155), pan))
        neck_yaw = max(-math.radians(45), min(math.radians(45), pan))
        # The SDK pose is in the fixed base frame. Rotate the baseline orientation
        # about its vertical axis, preserving its pitch and roll across pan commands.
        delta = pan - self.baseline_yaw
        c, s = math.cos(delta), math.sin(delta)
        pose = self.baseline.copy()
        pose[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ self.baseline[:3, :3]
        self.mini.goto_target(head=pose,
                              body_yaw=pan - neck_yaw, duration=0.3)


def jpeg_encoder(quality=JPEG_QUALITY, scale=1.0):
    """encode(image) -> JPEG bytes, or None if OpenCV refuses the image."""
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]

    def encode(image):
        if scale != 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', image, params)
        return jpeg.tobytes() if ok else None
    return encode


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='With --mode, flags of follow_tags.py (see its --help) '
                                            'are accepted as well.')
    parser.add_argument('--reachy-ip', default=os.environ.get('REACHY_IP'),
                        help="robot's IP address when running on a laptop (default: $REACHY_IP; "
                             "leave unset when running on the robot)")
    parser.add_argument('--encoders', type=int, default=2,
                        help='threads encoding frames at once (default: 2)')
    parser.add_argument('--quality', type=int, default=JPEG_QUALITY,
                        help=f'JPEG quality 1-100 (default: {JPEG_QUALITY})')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='shrink frames before encoding, e.g. 0.5 (default: 1, full size)')
    parser.add_argument('--stats', type=float, default=5.0,
                        help='seconds between timing reports, 0 for none (default: 5)')
    parser.add_argument('--mode', choices=['follow', 'scan', 'manual'], default=None,
                        help='run the on-robot head controller, starting in this mode, and serve the '
                             'operator port (default: off; the bridge obeys head_cmd from ROS)')
    parser.add_argument('--scan-step', type=float, default=25.0,
                        help='scan mode: degrees between stops (default: 25)')
    parser.add_argument('--scan-dwell', type=float, default=2.5,
                        help='scan mode: seconds to stare at each stop (default: 2.5)')
    parser.add_argument('--scan-pitch', type=float, default=None,
                        help='scan mode: pitch in degrees, positive looks down (default: --start-pitch)')
    parser.add_argument('--no-pitch', action='store_true',
                        help='follow mode: keep the pitch at --start-pitch instead of following tags '
                             'up and down')
    args, rest = parser.parse_known_args(argv)
    args.follow = None
    if args.mode is None:
        if rest:
            parser.error('unrecognized arguments: ' + ' '.join(rest))
    else:
        if args.scan_step <= 0 or args.scan_dwell < 0:
            parser.error('--scan-step must be positive and --scan-dwell must not be negative')
        import follow_tags
        args.follow = follow_tags.parse_args(rest)
    return args


def serve_client(robot, conn, addr, encode, args, **extra):
    """Stream to one ROS client until it goes. A client's failure never escapes."""
    print(f'connected: {addr}')
    try:
        pipeline.serve(robot, conn, encode, workers=args.encoders, stats_period=args.stats, **extra)
    except (ConnectionError, OSError) as err:
        print(f'disconnected: {err}')
    except Exception as err:                # noqa: BLE001  keep serving the next client
        print(f'client failed: {err!r}')
    finally:
        conn.close()


def run_controlled(mini, args, server, encode, operator_sock, stop):
    """--mode: head_control owns the camera and the head; ROS and the operator share them."""
    import head_control
    tee = head_control.FrameTee(mini.media.get_frame, on_error=stop.set)
    controller = head_control.HeadController(
        mini, args.follow, tee.reader(), args.mode, scan_step=args.scan_step,
        scan_dwell=args.scan_dwell, scan_pitch=args.scan_pitch, no_pitch=args.no_pitch)
    relay = pipeline.Relay()
    operator = head_control.OperatorServer(operator_sock, controller, tee.reader(), relay)
    ignore = head_control.IgnoreHeadCmd()

    def serve_ros():
        while True:
            try:
                conn, addr = server.accept()
            except OSError:
                return
            serve_client(ignore, conn, addr, encode, args, frames=tee.reader(),
                         pose_at=controller.exposure_pose, relay=relay)

    tee.start()
    operator.start()
    threading.Thread(target=serve_ros, daemon=True, name='ros-accept').start()
    print(f'head controller running in {args.mode} mode; ROS on port {protocol.PORT}, '
          f'operator on 127.0.0.1:{protocol.OPERATOR_PORT}')
    try:
        controller.run(stop)
    finally:
        operator.close()
        server.close()
        tee.stop()
    if tee.error is not None:
        raise RuntimeError(f'camera thread failed: {tee.error!r}') from tee.error


def main():
    args = parse_args()
    operator_sock = None
    if args.mode:
        import head_control
        try:
            operator_sock = head_control.bind_operator()
        except RuntimeError as err:
            sys.exit(f'bridge.py: {err}')
    server = socket.create_server(('0.0.0.0', protocol.PORT))
    print(f'connecting to Reachy at {args.reachy_ip or "(SDK defaults: local daemon if on the robot)"}')
    encode = jpeg_encoder(args.quality, args.scale)
    with connect(args.reachy_ip, automatic_body_yaw=False) as mini:
        if args.mode:
            stop = threading.Event()
            signal.signal(signal.SIGTERM, lambda signum, frame: stop.set())
            try:
                run_controlled(mini, args, server, encode, operator_sock, stop)
            except KeyboardInterrupt:
                pass
            print('stopped')
            return
        robot = Robot(mini)
        print(f'waiting for the ROS side on port {protocol.PORT}')
        while True:
            conn, addr = server.accept()
            serve_client(robot, conn, addr, encode, args)


if __name__ == '__main__':
    main()
