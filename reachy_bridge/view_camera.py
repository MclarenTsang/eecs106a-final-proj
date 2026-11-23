"""Show camera images received from the Reachy bridge.

    python view_camera.py                    # bridge on reachy-mini.local (works on a Mac)
    python view_camera.py <robot-ip>         # by IP: Windows and WSL can't resolve .local names
    REACHY_IP=<robot-ip> python view_camera.py
"""

import argparse
import os
import socket

import cv2
import numpy as np

import protocol


def main():
    parser = argparse.ArgumentParser(description="Show camera images from the Reachy bridge.")
    parser.add_argument("host", nargs="?",
                        default=os.environ.get("REACHY_IP", "reachy-mini.local"),
                        help="where bridge.py runs (default: $REACHY_IP, else reachy-mini.local)")
    host = parser.parse_args().host
    print(f"Connecting to Reachy at {host}:{protocol.PORT}...")

    try:
        with socket.create_connection(
            (host, protocol.PORT), timeout=15
        ) as conn:
            conn.settimeout(60)
            print("Connected! Press q in the camera window to quit.")
            conn.sendall(protocol.pack({"type": "next_frame"}))

            while True:
                header, payload = protocol.receive(conn)

                if header["type"] != "frame":
                    continue
                conn.sendall(protocol.pack({"type": "next_frame"}))

                image_bytes = np.frombuffer(payload, dtype=np.uint8)
                frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                cv2.imshow("Reachy camera", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except (OSError, ConnectionError) as error:
        print("Camera connection ended:", error)

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()