"""Serve the field map web page from the simulator: no ROS and no robots.

    python tools/field_map_demo.py --scenario hidden_box [--port 8770] [--speed 1.0] [--once]
    python tools/field_map_demo.py --scenario hidden_box --camera-image photo.jpg

Runs the scenario once, then replays the recording against the wall clock into a FieldMap
(tools/draw_field_map.py's Painter) and serves it on http://127.0.0.1:8770/ with the same
MapServer that field_map_node uses. The replay starts again after a pause unless --once.

The simulator has no YOLO, so the boxes of the scenario that perception can see stand in for
the detections: each is listed, under its label if the box has one and as "box" if not, only while
its centre is inside Reachy's field of view.
The state says `"simulated": true` so the page can say so. There is no camera image either:
/camera.jpg stays 404 unless --camera-image is given, and then that still is all it ever shows.
"""
import argparse
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402

import run_sim  # noqa: E402
from draw_field_map import Painter, arena_of  # noqa: E402  (also set up the package paths)
from replay import replay  # noqa: E402
from eye_bringup.field_map import FieldMap, encode_jpeg, encode_png  # noqa: E402
from eye_bringup.field_map_web import MapServer  # noqa: E402
from eye_sim.scenarios import SCENARIOS  # noqa: E402

RENDER_PERIOD = 0.25               # s of wall time between pictures
HOLD = 3.0                         # s the last picture stays before the replay starts again
CONFIDENCE = 0.9                   # of every simulated detection
DEFAULT_VIEW_DEG = 75.0            # as draw_field_map.draw() when the recording has no hfov


def in_view(camera, half_angle, x, y):
    """Is (x, y) inside the wedge of half-angle `half_angle` (rad) that `camera` = (x, y, yaw)
    looks along? Any range; the camera's own spot is not in view."""
    dx, dy = x - camera[0], y - camera[1]
    if math.hypot(dx, dy) < 1e-9:
        return False
    off = math.remainder(math.atan2(dy, dx) - camera[2], math.tau)
    return abs(off) <= half_angle


def simulated_objects(boxes, camera, half_angle):
    """What a detector would report: the boxes perception can see whose centre Reachy sees."""
    if camera is None or camera[2] is None:
        return []
    return [dict(label=b.get('label') or 'box', confidence=CONFIDENCE, x=b['cx'], y=b['cy'],
                 width=b['w'], depth=b['h'])
            for b in boxes
            if b.get('visible', True) and in_view(camera, half_angle, b['cx'], b['cy'])]


class Selection:
    """The search text. The HTTP thread sets it; the render step reads it."""

    def __init__(self):
        self._lock = threading.Lock()
        self._text = ''

    def set(self, text):
        with self._lock:
            self._text = text

    def get(self):
        with self._lock:
            return self._text


class Live(Painter):
    """A Painter that paces the replay by the wall clock and publishes a picture every 0.25 s."""

    def __init__(self, fm, rec, server, selection, speed, sleep, clock):
        super().__init__(fm, rec)
        self.server, self.selection = server, selection
        self.speed, self.sleep, self.clock = speed, sleep, clock
        eye = rec.meta.get('eye') or {}
        self.half = eye['hfov'] / 2 if eye.get('hfov') else math.radians(DEFAULT_VIEW_DEG) / 2
        self.boxes = rec.meta.get('boxes', [])
        self.camera = None             # (x, y, yaw), the latest
        self.t_start = self.wall_start = None
        self.published = -math.inf     # wall time of the last picture
        self.shown = None              # the search text in the last picture

    def __call__(self, t, stream, item, stack):
        super().__call__(t, stream, item, stack)
        if stream == 'camera':
            self.camera = tuple(float(v) for v in item['pose'])
        if self.t_start is None:
            self.t_start, self.wall_start = t, self.clock()
        late = self.wall_start + (t - self.t_start) / self.speed - self.clock()
        if late > 0:
            self.sleep(late)
        if self.clock() - self.published >= RENDER_PERIOD:
            self.publish(t)

    def render(self, t):
        eye = self.static_eye
        if eye:
            self.camera = (eye['x'], eye['y'], eye.get('axis'))
            self.fm.on_camera(t, *self.camera)
        self.fm.select(self.shown)
        self.fm.on_objects(t, simulated_objects(self.boxes, self.camera, self.half))
        return self.fm.render(t, thumbnail=False)

    def publish(self, t):
        self.shown = self.selection.get()
        image = self.render(t)
        state = self.fm.state(t)
        state['simulated'] = True
        self.server.set_map(encode_png(image), state)
        self.published = self.clock()

    def hold(self, seconds):
        """Keep the last picture up, redrawn when the search text changes."""
        end = self.clock() + seconds
        while (left := end - self.clock()) > 0:
            self.sleep(min(RENDER_PERIOD, left))
            if self.selection.get() != self.shown:
                self.publish(self.last_t)


def make_map(rec):
    eye = rec.meta.get('eye') or {}
    view = math.degrees(eye['hfov']) if eye.get('hfov') else DEFAULT_VIEW_DEG
    return FieldMap(arena_of(rec), rec.grid_resolution, 1.5, (0., 0., 0.), view_width_deg=view,
                    robot_radius=rec.meta.get('robot_radius', 0.105),
                    scene_boxes=rec.meta.get('boxes', []))


def run(rec, server, speed=1.0, once=False, sleep=time.sleep, clock=time.monotonic,
        selection=None, hold=HOLD):
    """Replay `rec` into `server` at `speed` times real time; again and again unless `once`."""
    selection = selection or Selection()
    extra = tuple(s for s in ('camera', 'truth') if rec.count(s))
    while True:
        fm = make_map(rec)
        live = Live(fm, rec, server, selection, speed, sleep, clock)
        replay(rec, robot_radius=fm.robot_radius, observer=live, extra_streams=extra)
        live.publish(live.last_t)
        live.hold(hold)
        if once:
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--scenario', required=True, choices=sorted(SCENARIOS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--speed', type=float, default=1.0,
                        help='replay speed, times real time')
    parser.add_argument('--once', action='store_true', help='stop after one pass')
    parser.add_argument('--camera-image', metavar='FILE',
                        help='a still shown as Reachy\'s camera (there is no real one here)')
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error('--speed must be positive')

    camera = None
    if args.camera_image:
        image = cv2.imread(args.camera_image)
        if image is None:
            print(f'field map demo: cannot read {args.camera_image}', file=sys.stderr)
            return 1
        camera = encode_jpeg(image)

    selection = Selection()
    server = MapServer(args.host, args.port, on_select=selection.set)
    try:
        server.start()                 # before the simulation: a taken port fails at once
    except OSError as e:
        print(f'field map demo: cannot listen on {args.host}:{args.port}: {e}', file=sys.stderr)
        return 1
    try:
        if camera is not None:
            server.set_camera(camera)
        rec = run_sim.run(args.scenario, seed=args.seed, record=True)['recording']
        print(f'field map demo: open http://{args.host}:{server.port}/  (Ctrl+C to stop)',
              flush=True)
        run(rec, server, args.speed, args.once, selection=selection)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
