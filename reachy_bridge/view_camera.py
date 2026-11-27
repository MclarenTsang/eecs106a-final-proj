"""Show camera images received from the Reachy bridge, and how fast and late they arrive.

    python view_camera.py                    # bridge on reachy-mini.local (works on a Mac)
    python view_camera.py <robot-ip>         # by IP: Windows and WSL can't resolve .local names
    REACHY_IP=<robot-ip> python view_camera.py

Every 5 s it prints a line like

    14.6 fps | robot clock -7.512 s (±4 ms) | frame age 182 ms

"robot clock" is how far the robot's clock is from this machine's (negative:
behind), measured by clock-sync pings. "frame age" is how old each frame is
when it arrives, with that offset taken out: the video delay. It needs a bridge
new enough to answer pings.
"""

import argparse
import os
import socket
import time

import cv2
import numpy as np

import protocol

SYNC_PERIOD = 1.0       # s between clock-sync pings
REPORT_PERIOD = 5.0     # s between printed lines


def main():
    parser = argparse.ArgumentParser(description="Show camera images from the Reachy bridge.")
    parser.add_argument("host", nargs="?",
                        default=os.environ.get("REACHY_IP", "reachy-mini.local"),
                        help="where bridge.py runs (default: $REACHY_IP, else reachy-mini.local)")
    host = parser.parse_args().host
    print(f"Connecting to Reachy at {host}:{protocol.PORT}...")

    sync = protocol.ClockSync()
    frames, ages = 0, []
    last_sync = last_report = time.time()

    try:
        with socket.create_connection(
            (host, protocol.PORT), timeout=15
        ) as conn:
            conn.settimeout(60)
            print("Connected! Press q in the camera window to quit.")
            conn.sendall(protocol.sync_request())

            while True:
                header, payload = protocol.receive(conn)
                now = time.time()

                if header["type"] == "sync_rep":
                    sync.add(header["t0"], header["t1"], now)
                    continue
                if header["type"] != "frame":
                    continue

                frames += 1
                if sync.ready:
                    ages.append(now - sync.to_local(header["stamp"]))
                if now - last_sync >= SYNC_PERIOD:
                    conn.sendall(protocol.sync_request(now))
                    last_sync = now
                if now - last_report >= REPORT_PERIOD:
                    print(report(frames / (now - last_report), sync, ages))
                    frames, ages, last_report = 0, [], now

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


def report(fps, sync, ages):
    """The line printed every few seconds."""
    if not sync.ready:
        return f"{fps:.1f} fps | no clock-sync replies (bridge too old?), frame age unknown"
    age = f"frame age {1000 * float(np.median(ages)):.0f} ms" if ages else "no frames"
    return (f"{fps:.1f} fps | robot clock {sync.offset:+.3f} s "
            f"(±{1000 * sync.uncertainty:.0f} ms) | {age}")


if __name__ == "__main__":
    main()
