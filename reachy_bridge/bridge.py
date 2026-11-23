"""Reachy Mini side of the bridge. Runs in its own Python 3.11+ environment, not in ROS.

    python bridge.py                                # on the robot itself (over SSH)
    python bridge.py --reachy-ip <robot-ip>         # on a laptop: needs the camera extra, see README
    REACHY_IP=<robot-ip> python bridge.py           # same, from the environment

SKELETON for workstream A. Connecting and reading the head pose work against the
robot (daemon 1.3.0, SDK 1.3.0). Lines still marked CHECK have not been run on it.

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
import os
import socket
import threading
import time

import cv2
import numpy as np
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

import protocol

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


def listen_for_commands(conn, mini, requests):
    while True:
        try:
            header, _ = protocol.receive(conn)
        except (ConnectionError, OSError):
            return  # client left, serve() notices and goes back to waiting
        if header['type'] == 'next_frame':
            requests.release()
        elif header['type'] == 'head_cmd':
            # TODO(A) pan beyond the head's own yaw range needs body_yaw as well.
            # CHECK on the robot. In SDK 1.3.0 goto_target's body_yaw defaults to 0.0,
            # so each call also turns the body back to 0.
            mini.goto_target(head=create_head_pose(yaw=header['pan'], degrees=False),
                             duration=0.3)


def serve(mini, conn):
    # only send a frame when the client asks for one. otherwise frames queue up
    # on the wifi and the client gets pictures that are ~1 s old
    requests = threading.Semaphore(0)
    listener = threading.Thread(target=listen_for_commands, args=(conn, mini, requests), daemon=True)
    listener.start()
    while True:
        if not requests.acquire(timeout=1.0):
            if not listener.is_alive():
                raise ConnectionError('client went away')
            continue
        stamp = time.time()                          # as close to capture as we can get
        frame = mini.media.get_frame()               # CHECK BGR numpy array, or None (WebRTC on a remote laptop)
        while frame is None:
            time.sleep(0.005)
            stamp = time.time()
            frame = mini.media.get_frame()
        ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            conn.sendall(protocol.pack({'type': 'frame', 'stamp': stamp, 'head_yaw': head_yaw(mini)},
                                       jpeg.tobytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reachy-ip', default=os.environ.get('REACHY_IP'),
                        help="robot's IP address when running on a laptop (default: $REACHY_IP; "
                             "leave unset when running on the robot)")
    args = parser.parse_args()

    server = socket.create_server(('0.0.0.0', protocol.PORT))
    print(f'connecting to Reachy at {args.reachy_ip or "(SDK defaults: local daemon if on the robot)"}')
    with connect(args.reachy_ip) as mini:
        print(f'waiting for the ROS side on port {protocol.PORT}')
        while True:
            conn, addr = server.accept()
            print(f'connected: {addr}')
            try:
                serve(mini, conn)
            except (ConnectionError, OSError) as err:
                print(f'disconnected: {err}')
            finally:
                conn.close()


if __name__ == '__main__':
    main()
