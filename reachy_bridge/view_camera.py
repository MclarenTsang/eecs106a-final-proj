"""Show camera images received from the Reachy bridge, and save them for perception checks.

    python view_camera.py                    # bridge on reachy-mini.local (works on a Mac)
    python view_camera.py <robot-ip>         # by IP: Windows and WSL can't resolve .local names
    REACHY_IP=<robot-ip> python view_camera.py

    python view_camera.py <robot-ip> --save-dir board/      # press s to save a frame (calibration, B1)
    python view_camera.py <robot-ip> --record run1/         # save every frame (perception checks, B2)
    python view_camera.py <robot-ip> --check                # draw tag ids and ranges (B1 tape test)

Saved frames are frame_<capture stamp>.jpg, the bridge's own JPEG bytes, so
tools/calibrate_camera.py and tools/perception_check.py can read them as they are.
--check needs pyyaml, and uses src/eye_perception/config/camera.yaml and tags.yaml.
Keys: q quits, s saves a frame.
"""

import argparse
import os
import socket
import sys

import cv2
import numpy as np

import protocol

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
        cfg, robot_tags, anchor_tags = load_tags(tags_yaml)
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

    saved = 0
    try:
        with socket.create_connection(
            (args.host, protocol.PORT), timeout=15
        ) as conn:
            conn.settimeout(60)
            print("Connected! Press q in the camera window to quit"
                  + (", s to save a frame." if args.save_dir else "."))

            while True:
                header, payload = protocol.receive(conn)

                if header["type"] != "frame":
                    continue

                image_bytes = np.frombuffer(payload, dtype=np.uint8)
                frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                stamp = float(header.get("stamp", 0.0))
                if args.record:
                    save_jpeg(args.record, stamp, payload)
                    saved += 1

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


if __name__ == "__main__":
    main()
