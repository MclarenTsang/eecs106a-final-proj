"""Serve read-only JPEG camera frames through a local SSH tunnel."""
import socket
import struct
import time

import cv2
from reachy_mini import ReachyMini


def stream(client):
    with ReachyMini(connection_mode='localhost_only', automatic_body_yaw=False) as mini:
        client.sendall(b'REACHY_PREVIEW/1\n')
        while True:
            frame = mini.media.get_frame()
            if frame is not None:
                if frame.shape[1] > 960:
                    frame = cv2.resize(frame, (960, round(960 * frame.shape[0] / frame.shape[1])),
                                       interpolation=cv2.INTER_AREA)
                ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    client.sendall(struct.pack('!I', jpeg.size) + jpeg.tobytes())
            time.sleep(0.16)


if __name__ == '__main__':
    with socket.create_server(('127.0.0.1', 8107)) as server:
        server.settimeout(120)
        print('Reachy read-only camera tunnel is ready', flush=True)
        while True:
            try:
                client, _ = server.accept()
            except TimeoutError:
                break
            with client:
                client.settimeout(5)
                try:
                    stream(client)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
