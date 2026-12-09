"""Show camera images received from the Reachy bridge, how fast and late they arrive, and save them.

    python view_camera.py                    # bridge on reachy-mini.local (works on a Mac)
    python view_camera.py <robot-ip>         # by IP: Windows and WSL can't resolve .local names
    REACHY_IP=<robot-ip> python view_camera.py

    python view_camera.py <robot-ip> --save-dir board/      # press s to save a frame (calibration, B1)
    python view_camera.py <robot-ip> --record run1/         # save every frame (perception checks, B2)
    python view_camera.py <robot-ip> --check                # draw tag ids and ranges (B1 tape test)

Every 5 s it prints a line like

    14.6 fps | robot clock -7.512 s (±4 ms) | frame age 182 ms

"robot clock" is how far the robot's clock is from this machine's (negative:
behind), measured by clock-sync pings. "frame age" is how old each frame is
when it arrives, with that offset taken out: the video delay. It needs a bridge
new enough to answer pings.

Saved frames are frame_<stamp>.jpg, the bridge's own JPEG bytes, so
tools/calibrate_camera.py and tools/perception_check.py read them as they are.
The stamp is the bridge's capture time in the BRIDGE's clock (consistent within
a recording; add the printed robot-clock offset to compare with laptop times).
--check needs pyyaml, and uses src/eye_perception/config/camera.yaml and tags.yaml.
Keys: q quits, s saves a frame.
"""

import argparse
import os
import socket
import sys
import time

import cv2
import numpy as np

import protocol

SYNC_PERIOD = 1.0       # s between clock-sync pings
REPORT_PERIOD = 5.0     # s between printed lines
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "src", "eye_perception", "config")


def frame_name(stamp):
    """File name for a frame captured at `stamp` (unix seconds, the bridge's clock)."""
    return f"frame_{stamp:.3f}.jpg"


def save_jpeg(folder, stamp, jpeg_bytes):
    """Write the bridge's JPEG bytes unchanged. Returns the path."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, frame_name(stamp))
    with open(path, "wb") as f:
        f.write(jpeg_bytes)
    return path


class TagChecker:
    """Draws every tag the detector finds, with its range, onto each frame (--check)."""

    def __init__(self, camera_yaml, tags_yaml):
        sys.path.insert(0, os.path.join(ROOT, "src", "eye_perception"))
        from eye_perception.camera_info import load_camera_yaml
        from eye_perception.overlay import draw
        from eye_perception.tag_detector import Detector
        from eye_perception.tag_pipeline import load_tags

        cam = load_camera_yaml(camera_yaml)
        cfg, robot_tags, anchor_tags, _ = load_tags(tags_yaml)
        self.K, self.dist, self.size = cam["K"], cam["dist"], (cam["width"], cam["height"])
        self.sizes = {i: float(cfg["robot_tag_size"]) for i in robot_tags}
        self.sizes.update({i: float(cfg["anchor_tag_size"]) for i in anchor_tags})
        self.detector = Detector(cfg["dictionary"])
        self._draw = draw

    def __call__(self, frame):
        h, w = frame.shape[:2]
        note = [] if (w, h) == self.size else [
            f"frame is {w}x{h} but camera.yaml is {self.size[0]}x{self.size[1]}: ranges are wrong"]
        return self._draw(frame, self.detector.detect(frame), self.sizes, self.K, self.dist, note)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show camera images from the Reachy bridge.")
    parser.add_argument("host", nargs="?",
                        default=os.environ.get("REACHY_IP", "reachy-mini.local"),
                        help="where bridge.py runs (default: $REACHY_IP, else reachy-mini.local)")
    parser.add_argument("--save-dir", help="press s to save the current frame here")
    parser.add_argument("--record", help="save every frame here")
    parser.add_argument("--check", action="store_true", help="draw detected tags and their ranges")
    parser.add_argument("--camera", default=os.path.join(CONFIG, "camera.yaml"))
    parser.add_argument("--tags", default=os.path.join(CONFIG, "tags.yaml"))
    args = parser.parse_args(argv)
    checker = TagChecker(args.camera, args.tags) if args.check else None
    print(f"Connecting to Reachy at {args.host}:{protocol.PORT}...")

    sync = protocol.ClockSync()
    frames, ages, saved = 0, [], 0
    last_sync = last_report = time.time()

    try:
        with socket.create_connection(
            (args.host, protocol.PORT), timeout=15
        ) as conn:
            conn.settimeout(60)
            print("Connected! Press q in the camera window to quit"
                  + (", s to save a frame." if args.save_dir else "."))
            conn.sendall(protocol.sync_request())
            for _ in range(protocol.FRAMES_IN_FLIGHT):
                conn.sendall(protocol.frame_request())

            while True:
                header, payload = protocol.receive(conn)
                now = time.time()

                if header["type"] == "sync_rep":
                    sync.add(header["t0"], header["t1"], now)
                    continue
                if header["type"] != "frame":
                    continue
                conn.sendall(protocol.frame_request())

                frames += 1
                stamp = float(header.get("stamp", 0.0))
                if sync.ready:
                    ages.append(now - sync.to_local(stamp))
                if now - last_sync >= SYNC_PERIOD:
                    conn.sendall(protocol.sync_request(now))
                    last_sync = now
                if now - last_report >= REPORT_PERIOD:
                    print(report(frames / (now - last_report), sync, ages))
                    frames, ages, last_report = 0, [], now
                if args.record:
                    save_jpeg(args.record, stamp, payload)
                    saved += 1

                image_bytes = np.frombuffer(payload, dtype=np.uint8)
                frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                cv2.imshow("Reachy camera", checker(frame) if checker else frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and args.save_dir:
                    print("saved", save_jpeg(args.save_dir, stamp, payload))

    except (OSError, ConnectionError) as error:
        print("Camera connection ended:", error)

    finally:
        cv2.destroyAllWindows()
        if args.record:
            print(f"recorded {saved} frames in {args.record}")


def report(fps, sync, ages):
    """The line printed every few seconds."""
    if not sync.ready:
        return f"{fps:.1f} fps | no clock-sync replies (bridge too old?), frame age unknown"
    age = f"frame age {1000 * float(np.median(ages)):.0f} ms" if ages else "no frames"
    return (f"{fps:.1f} fps | robot clock {sync.offset:+.3f} s "
            f"(±{1000 * sync.uncertainty:.0f} ms) | {age}")


if __name__ == "__main__":
    main()
