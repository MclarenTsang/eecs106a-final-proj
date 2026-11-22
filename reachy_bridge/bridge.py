"""Reachy Mini side of the bridge. Runs in its own Python 3.11+ environment, not in ROS.

    python bridge.py            # then start the ROS side

SKELETON for workstream A. NOT YET RUN ON THE ROBOT. The SDK calls below are
taken from the Reachy Mini docs; check each one against the SDK version on
the robot (marked CHECK) before trusting it.

Why a separate process: ROS 2 Humble is tied to Python 3.10 and the Reachy
Mini SDK needs a newer Python. They talk over a local TCP socket instead
(see protocol.py).
"""
import socket
import threading
import time

import cv2
import numpy as np
from reachy_mini import ReachyMini                   # CHECK import path
from reachy_mini.utils import create_head_pose       # CHECK

import protocol

JPEG_QUALITY = 85


def head_yaw(mini):
    """Head yaw in rad, from the 4x4 head pose."""
    T = np.asarray(mini.get_current_head_pose())     # CHECK returns a 4x4 matrix
    return float(np.arctan2(T[1, 0], T[0, 0]))


def listen_for_commands(conn, mini):
    while True:
        header, _ = protocol.receive(conn)
        if header['type'] == 'head_cmd':
            # TODO(A) pan beyond the head's own yaw range needs body_yaw as well.
            mini.goto_target(head=create_head_pose(yaw=header['pan'], degrees=False),   # CHECK
                             duration=0.3)


def serve(mini, conn):
    threading.Thread(target=listen_for_commands, args=(conn, mini), daemon=True).start()
    while True:
        stamp = time.time()                          # as close to capture as we can get
        frame = mini.media.get_frame()               # CHECK BGR numpy array, or None
        if frame is None:
            time.sleep(0.005)
            continue
        ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            conn.sendall(protocol.pack({'type': 'frame', 'stamp': stamp, 'head_yaw': head_yaw(mini)},
                                       jpeg.tobytes()))


def main():
    server = socket.create_server(('0.0.0.0', protocol.PORT))
    print(f'waiting for the ROS side on port {protocol.PORT}')
    with ReachyMini() as mini:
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
