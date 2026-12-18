"""One top-down picture of the whole field in `world`: what the LiDAR maps and what Reachy sees.

    fm = FieldMap(arena=(2.0, 1.5))
    fm.on_state(stamp, pose)            # /state: the EKF pose (odometry corrected by camera fixes)
    fm.on_odom(pose)                    # /odom
    fm.on_scan(stamp, ranges, angle_min, angle_increment, range_min, range_max)    # /scan
    fm.on_grid(data, resolution, origin)  # /eye/obstacle_grid
    fm.on_fix(now, pose)                # /eye/robot_fix
    fm.on_camera(now, x, y, yaw)        # /eye/camera_pose
    fm.on_objects(now, parse_objects(text))     # /eye/objects: what YOLO found, in world
    image = fm.render(now)              # BGR picture, ready for cv2.imwrite
    fm.state(now)                       # the same facts as a JSON-ready dict, for the web page

The LiDAR layer is a LidarMap on a grid of the arena plus a margin all round, so the room's walls
and furniture outside the arena show up. Every scan is mapped at the EKF pose interpolated to the
scan's stamp, so the map is built with poses from vision: mapping with poses that the camera
corrects, which odometry alone would smear (the grey dashed trail is where odometry thought it was).

Pure numpy and cv2, no ROS: field_map_node feeds it from the topics and tools/draw_field_map.py
from a recording, so there is one renderer. `now` is a clock that only goes forward, in seconds
from the caller. It is used for ages and the clock label and never compared with message stamps,
because the robots' clocks differ from the laptop's.
"""
import json
import math
import os
from collections import deque

import cv2
import numpy as np

from eye_planning.costmap import LidarMap, PoseHistory, laser_pose, remember

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
PANEL_WIDTH = 340                  # px, the legend to the right of the map
MIN_HEIGHT = 640                   # px, enough for the legend, the status lines and six objects
TRAIL_MAX = 4000                   # points kept per trail
FIXES_MAX = 400
FIX_SPACING = 0.01                 # m the EKF pose must move for another camera fix to be drawn
STALE = 2.0                        # s without a camera pose or image before they are not drawn
OBJECTS_STALE = 3.0                # s without a detection message before the objects are dropped
LABEL_MAX = 40                     # characters of an object label that are kept
VIEW_RANGE = 2.5                   # m, how far the field-of-view wedge reaches
HISTORY = 5.0                      # s of EKF poses kept to place scans
PENDING_MAX = 20


def _sane(*values):
    """True if every value is finite and under a million (m or rad), so it stays a pixel cv2 takes.
    Not for stamps: those are seconds since 1970."""
    return all(math.isfinite(v) and abs(v) < 1e6 for v in values)


def _ray(x, y, angle):
    """The point VIEW_RANGE along a ray. cv2 clips what lies outside the picture."""
    return x + VIEW_RANGE * math.cos(angle), y + VIEW_RANGE * math.sin(angle)


def bgr(code):
    """'#rrggbb' as the (b, g, r) tuple cv2 wants."""
    code = code.lstrip('#')
    return tuple(int(code[i:i + 2], 16) for i in (4, 2, 0))


BACKGROUND, UNSEEN, FREE = bgr('#f9f9f9'), bgr('#e7e7e7'), bgr('#ffffff')
DARK, GRAY = bgr('#191919'), bgr('#666666')
AQUA, ORANGE, YELLOW = bgr('#00b894'), bgr('#f47230'), bgr('#f2a600')
GREEN, BLUE, MAGENTA, VIOLET = bgr('#008a17'), bgr('#257de0'), bgr('#ee7fac'), bgr('#6a4ce2')
# The eighth hue, checked against the seven above on #f9f9f9 with the dataviz validator: it is at
# least 28 apart from each of them (normal vision) and 11 (green) or more under colour blindness.
CRIMSON = bgr('#990038')

VIEWER_HTML = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Field map</title>
<style>
  html, body { margin: 0; height: 100%; background: #f9f9f9; font: 14px sans-serif; color: #666; }
  canvas { display: block; width: 100vw; height: 100vh; object-fit: contain; }
  #wait { position: fixed; top: 8px; left: 8px; }
</style>
<div id="wait">waiting for map.png ...</div>
<canvas id="view" width="2" height="2"></canvas>
<script>
  // Load each new copy off-screen and paint it only once it has decoded, so a read that catches
  // the file half written never shows a broken image and the picture never flickers.
  var view = document.getElementById('view'), wait = document.getElementById('wait');
  var ctx = view.getContext('2d'), busy = false;
  function refresh() {
    if (busy) return;
    busy = true;
    var next = new Image();
    next.onload = function () {
      view.width = next.naturalWidth;
      view.height = next.naturalHeight;
      ctx.drawImage(next, 0, 0);
      wait.style.display = 'none';
      busy = false;
    };
    next.onerror = function () { busy = false; };
    next.src = 'map.png?t=' + Date.now();
  }
  setInterval(refresh, 500);
  refresh();
</script>
"""


def write(image, path):
    """Write a PNG so that a reader never sees half of it. False if the file could not be written
    (on a Docker bind mount the host browser may hold it open)."""
    tmp = path + '.tmp.png'
    try:
        if not cv2.imwrite(tmp, image):
            return False
        os.replace(tmp, path)
    except (OSError, cv2.error):
        return False
    return True


def _number(value):
    """`value` as a finite float, or None."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _size(item, name):
    """A non-negative size in m under `name` or `name_m`, or None."""
    for key in (name, name + '_m'):
        value = _number(item.get(key))
        if value is not None and value >= 0:
            return value
    return None


def _record(item):
    """One object record from whatever a detector wrote, or None without a finite position."""
    if not isinstance(item, dict):
        return None
    x, y = _number(item.get('x')), _number(item.get('y'))
    if x is None or y is None:
        for key in ('xyz', 'position', 'contact_xyz'):
            xyz = item.get(key)
            if isinstance(xyz, (list, tuple)) and len(xyz) >= 2:
                x, y = _number(xyz[0]), _number(xyz[1])
                break
    if x is None or y is None:
        return None
    label = next((str(item[k]).strip() for k in ('label', 'class', 'name')
                  if item.get(k) is not None and str(item[k]).strip()), 'object')
    radius = _size(item, 'radius')
    width, depth = _size(item, 'width'), _size(item, 'depth')
    if radius is not None:                    # a circle's footprint when no size was given
        width = 2 * radius if width is None else width
        depth = 2 * radius if depth is None else depth
    return {'label': label, 'confidence': _number(item.get('confidence')), 'x': x, 'y': y,
            'width': width, 'depth': depth, 'height': _size(item, 'height'), 'radius': radius}


def parse_objects(text):
    """The records in a JSON detection message: a list, or a dict with an `objects` list. Items
    without a finite position are dropped; bad input gives []. The detector's key names are still
    settling, so the alternatives it has used are read here and nowhere else."""
    if not isinstance(text, str):
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = data.get('objects')
    if not isinstance(data, list):
        return []
    return [rec for rec in map(_record, data) if rec is not None]


def matches(label, query):
    """Whether `query` is part of `label`, ignoring case. A blank query matches nothing."""
    query = query.strip().lower() if isinstance(query, str) else ''
    return bool(query) and query in str(label).lower()


def encode_png(image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('the picture could not be encoded as PNG')
    return data.tobytes()


def encode_jpeg(image, quality=80):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('the picture could not be encoded as JPEG')
    return data.tobytes()


def _diamond(img, centre, radius, color, thickness=-1):
    """A diamond, the shape only detected objects have."""
    x, y = centre
    points = np.array([(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)], np.int32)
    if thickness < 0:
        cv2.fillPoly(img, [points], color, AA)
    else:
        cv2.polylines(img, [points], True, color, thickness, AA)


def _dashed(img, pts, color, thickness=1, dash=6, gap=4):
    """A dashed polyline through pixel points."""
    on, left = True, float(dash)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        length = math.hypot(bx - ax, by - ay)
        pos = 0.0
        while pos < length:
            step = min(left, length - pos)
            if on:
                p = (round(ax + (bx - ax) * pos / length), round(ay + (by - ay) * pos / length))
                q = (round(ax + (bx - ax) * (pos + step) / length),
                     round(ay + (by - ay) * (pos + step) / length))
                cv2.line(img, p, q, color, thickness, AA)
            pos += step
            left -= step
            if left <= 1e-9:
                on = not on
                left = float(dash if on else gap)


def _blend(region, mask, color, alpha):
    """Mix `color` into the masked pixels of a float image."""
    region[mask] = region[mask] * (1.0 - alpha) + np.asarray(color, dtype=float) * alpha


def _tint(color, alpha):
    """What `color` at `alpha` looks like on white."""
    return tuple(int(round(255 * (1 - alpha) + c * alpha)) for c in color)


class FieldMap:

    def __init__(self, arena=(2.0, 1.5), resolution=0.025, margin=1.5, laser=(0., 0., 0.),
                 view_width_deg=75.0, robot_radius=0.105, anchors=(), scene_boxes=(), scale=200):
        self.arena = (float(arena[0]), float(arena[1]))
        self.res = float(resolution)
        self.laser = tuple(laser)
        self.view = math.radians(view_width_deg)
        self.robot_radius = robot_radius
        self.anchors = [(a[0], float(a[1]), float(a[2])) for a in anchors]
        self.scene_boxes = list(scene_boxes)
        self.scale = scale

        # The margin is a whole number of cells, so the LiDAR cells line up with the arena's.
        self.pad = int(round(margin / self.res))
        self.arena_cells = tuple(int(round(a / self.res)) for a in self.arena)       # nx, ny
        shape = (self.arena_cells[1] + 2 * self.pad, self.arena_cells[0] + 2 * self.pad)
        self.x0 = self.y0 = -self.pad * self.res
        self.x1, self.y1 = self.x0 + shape[1] * self.res, self.y0 + shape[0] * self.res
        self.width = int(round((self.x1 - self.x0) * scale))
        self.height = int(round((self.y1 - self.y0) * scale))
        self._shape = shape
        self.query = ''                                    # the object being looked for
        self.reset()

    def reset(self):
        """Forget everything seen so far (LiDAR picture, trails, fixes, plan, objects, camera) for a
        clean run. The geometry and the search text stay."""
        self.lidar = LidarMap(self._shape, self.res, origin=(self.x0, self.y0), decay=1.0)
        self.history = PoseHistory(HISTORY)
        self.pending = deque(maxlen=PENDING_MAX)
        self.last_mapped = -math.inf
        self.scan_points = np.zeros((0, 2))
        self.pose = None                                   # latest EKF pose
        self.ekf_trail = deque(maxlen=TRAIL_MAX)
        self.odom_trail = deque(maxlen=TRAIL_MAX)
        self.truth_trail = deque(maxlen=TRAIL_MAX)
        self._odom = None                                  # latest raw odometry pose
        self._world_from_odom = None                       # (dyaw, tx, ty), set at the first state
        self.memory = self.latest = None                   # Reachy's grid: remembered and newest
        self.grid_offset = (0, 0)                          # its cell (0, 0) in the LiDAR grid
        self.fixes = deque(maxlen=FIXES_MAX)
        self._fixed_at = None                              # EKF position when the last fix was kept
        self.fix_now = None
        self.camera = None                                 # (now, x, y, yaw)
        self.plan = None
        self.goal = None
        self.image = None                                  # (now, bgr)
        self.objects = []                                  # detections, as parse_objects returns
        self.objects_at = None                             # when they arrived

    # geometry --------------------------------------------------------------------------------

    def to_pixel(self, x, y):
        """Pixel (column, row) of a world point in the map part of the picture. +y is up."""
        return (int(round((x - self.x0) * self.scale)), int(round((self.y1 - y) * self.scale)))

    def _pixels(self, points):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.stack([np.round((pts[:, 0] - self.x0) * self.scale),
                         np.round((self.y1 - pts[:, 1]) * self.scale)], axis=1).astype(np.int32)

    # inputs ----------------------------------------------------------------------------------

    def on_state(self, stamp, pose):
        """The EKF pose with its message stamp. Maps any scans that were waiting for it."""
        pose = tuple(float(v) for v in pose)
        if not math.isfinite(stamp) or not _sane(*pose):
            return
        self.history.add(stamp, pose)
        if stamp == self.history.stamps[-1]:
            self.pose = pose
            self._append(self.ekf_trail, pose)
        if self._world_from_odom is None and self._odom is not None:
            # The one moment the two agree: from here on odometry runs unaided, in the world.
            dyaw = pose[2] - self._odom[2]
            c, s = math.cos(dyaw), math.sin(dyaw)
            self._world_from_odom = (dyaw, pose[0] - (c * self._odom[0] - s * self._odom[1]),
                                     pose[1] - (s * self._odom[0] + c * self._odom[1]))
            self._append(self.odom_trail, self._to_world(self._odom))
        self._map_pending()

    def on_odom(self, pose):
        """Raw odometry. Its trail is what odometry alone would have believed."""
        pose = tuple(float(v) for v in pose)
        if not _sane(*pose):
            return
        self._odom = pose
        if self._world_from_odom is not None:
            self._append(self.odom_trail, self._to_world(self._odom))

    def _to_world(self, pose):
        dyaw, tx, ty = self._world_from_odom
        c, s = math.cos(dyaw), math.sin(dyaw)
        return (c * pose[0] - s * pose[1] + tx, s * pose[0] + c * pose[1] + ty, pose[2] + dyaw)

    @staticmethod
    def _append(trail, pose):
        if not trail or math.hypot(pose[0] - trail[-1][0], pose[1] - trail[-1][1]) > 0.01:
            trail.append((pose[0], pose[1]))

    def on_scan(self, stamp, ranges, angle_min, angle_increment, range_min, range_max):
        """Queue a scan; it is mapped once the pose at its stamp is known."""
        ranges = np.asarray(ranges, dtype=float)
        if (not len(ranges) or not math.isfinite(stamp) or not math.isfinite(angle_min) or
                not math.isfinite(angle_increment) or not angle_increment or
                not 0.0 <= range_min < range_max < math.inf):
            return
        self.pending.append((stamp, (ranges, angle_min, angle_increment, range_min, range_max)))
        self._map_pending()

    def _map_pending(self):
        if not self.pending or not self.history.stamps:
            return
        scans = sorted(self.pending, key=lambda item: item[0])
        self.pending.clear()
        for stamp, scan in scans:
            if stamp <= self.last_mapped:
                continue
            if stamp > self.history.stamps[-1]:
                self.pending.append((stamp, scan))           # the pose for it has not arrived
                continue
            pose = self.history.at(stamp)
            if pose is not None:                             # None: older than anything we know
                self._map(laser_pose(pose, self.laser), scan)
                self.last_mapped = stamp

    def _map(self, laser, scan):
        ranges, angle_min, increment, range_min, range_max = scan
        self.lidar.update(laser, ranges, increment, range_min, range_max, angle_min)
        hit = np.isfinite(ranges) & (ranges >= range_min) & (ranges < range_max)
        angle = laser[2] + angle_min + np.arange(len(ranges))[hit] * increment
        self.scan_points = np.stack([laser[0] + ranges[hit] * np.cos(angle),
                                     laser[1] + ranges[hit] * np.sin(angle)], axis=1)

    def on_grid(self, data, resolution, origin=(0.0, 0.0)):
        """Reachy's obstacle grid: 0 free, 100 blocked, -1 not seen, rows along y.

        Drawn where `origin` (its cell (0, 0), in world) puts it, so a non-zero origin is fine. False,
        and the layer is left as it was, if the grid cannot be placed on our cells: another
        resolution (compared to 1e-4 of it, as the message holds a float32), an origin that is not
        on a cell corner of ours, or no overlap with the arena.
        """
        data = np.asarray(data, dtype=np.int8)
        if data.ndim != 2 or not data.size or not _sane(resolution, *origin) or \
                abs(resolution - self.res) > 1e-4 * self.res:
            return False
        cells = ((origin[0] - self.x0) / self.res, (origin[1] - self.y0) / self.res)
        offset = tuple(int(round(c)) for c in cells)
        if max(abs(c - o) for c, o in zip(cells, offset)) > 0.1:
            return False
        if not (self.pad < offset[0] + data.shape[1] and offset[0] < self.pad + self.arena_cells[0]
                and self.pad < offset[1] + data.shape[0]
                and offset[1] < self.pad + self.arena_cells[1]):
            return False
        self.memory = remember(self.memory, data)
        self.latest = data
        self.grid_offset = offset
        return True

    def on_fix(self, now, pose):
        """A camera fix of the robot. Its dot is kept only if the robot has moved since the last
        kept one, so a robot standing still does not fill the list with dots under itself."""
        if not math.isfinite(now) or not _sane(*pose):
            return
        self.fix_now = now
        here = None if self.pose is None else self.pose[:2]
        if here is None or self._fixed_at is None or \
                math.dist(here, self._fixed_at) >= FIX_SPACING:
            self.fixes.append((float(pose[0]), float(pose[1])))
            self._fixed_at = here

    def on_camera(self, now, x, y, yaw):
        """Where the camera is and the direction it looks, in world (`yaw` None: not known)."""
        if not math.isfinite(now) or not _sane(x, y) or (yaw is not None and not _sane(yaw)):
            return
        self.camera = (now, float(x), float(y), None if yaw is None else float(yaw))

    def on_plan(self, points):
        pts = None if points is None else np.asarray(points, dtype=float).reshape(-1, 2)
        if pts is not None and not _sane(*pts.ravel()):
            return
        self.plan = pts if pts is not None and len(pts) else None

    def on_goal(self, xy):
        if xy is None:
            self.goal = None
        elif _sane(*xy):
            self.goal = (float(xy[0]), float(xy[1]))

    def on_truth(self, pose):
        """Simulator ground truth, for comparison."""
        if not _sane(*pose):
            return
        self._append(self.truth_trail, pose)

    def on_image(self, now, bgr_image):
        self.image = (now, bgr_image)

    def on_objects(self, now, objects):
        """Replace the detections with the valid ones in `objects`; how many were kept."""
        if not math.isfinite(now):
            return 0
        kept = []
        for item in objects:
            rec = _record(item)
            if rec is None or not _sane(rec['x'], rec['y']):
                continue
            rec['label'] = rec['label'][:LABEL_MAX]
            for key in ('width', 'depth', 'height', 'radius'):
                if rec[key] is not None and not _sane(rec[key]):
                    rec[key] = None
            kept.append(rec)
        self.objects, self.objects_at = kept, now
        return len(kept)

    def select(self, query):
        """The name to look for: matching objects are drawn highlighted. '' or None clears."""
        self.query = '' if query is None else str(query).strip()

    def _live_objects(self, now):
        fresh = self.objects_at is not None and now - self.objects_at <= OBJECTS_STALE
        return self.objects if fresh else []

    def camera_fresh(self, now):
        """Whether there is a camera image that is not stale (no encoding)."""
        return self.image is not None and now - self.image[0] <= STALE

    def camera_jpeg(self, now):
        """Reachy's latest camera image as JPEG, None if there is none or it is stale."""
        if not self.camera_fresh(now):
            return None
        return encode_jpeg(self.image[1])

    def remaining(self):
        """Distance along the current plan from the closest projection to the actual drive goal.
        A partial path, a path to the previous goal or an empty plan gives no estimate.
        """
        if (self.pose is None or self.plan is None or self.goal is None or len(self.plan) < 2
                or math.dist(self.plan[-1], self.goal) > 0.03):
            return None
        start = self.plan[:-1]
        step = np.diff(self.plan, axis=0)
        lengths = np.linalg.norm(step, axis=1)
        delta = np.asarray(self.pose[:2]) - start
        t = np.clip(np.sum(delta * step, axis=1) / np.maximum(lengths ** 2, 1e-12), 0, 1)
        offsets = np.linalg.norm(delta - t[:, None] * step, axis=1)
        i = int(np.argmin(offsets))
        return float(offsets[i] + (1 - t[i]) * lengths[i] + lengths[i + 1:].sum())

    def state(self, now):
        """What the picture shows, as plain numbers for the web page. The map entry is how a world
        point becomes a pixel: px = left + (x - x_min) * scale, py = top + (y_max - y) * scale."""
        camera = None
        if self.camera is not None:
            stamp, x, y, yaw = self.camera
            camera = {'x': x, 'y': y, 'yaw': yaw, 'age': max(now - stamp, 0.0)}
        photo = None
        if self.image is not None and now - self.image[0] <= STALE:
            shape = self.image[1].shape
            photo = {'width': int(shape[1]), 'height': int(shape[0]),
                     'age': max(now - self.image[0], 0.0)}
        objects = [{'label': o['label'], 'confidence': o['confidence'], 'x': o['x'], 'y': o['y'],
                    'width': o['width'], 'depth': o['depth'], 'height': o['height'],
                    'radius': o['radius'],
                    'selected': matches(o['label'], self.query)}
                   for o in self._live_objects(now)]
        return {
            'time': float(now),
            'arena': list(self.arena),
            'image': {'width': self.width + PANEL_WIDTH, 'height': max(self.height, MIN_HEIGHT)},
            'map': {'left': 0, 'top': 0, 'scale': float(self.scale), 'x_min': float(self.x0),
                    'y_max': float(self.y1)},
            'robot': None if self.pose is None else
            {'x': self.pose[0], 'y': self.pose[1], 'yaw': self.pose[2]},
            'camera': camera,
            'camera_image': photo,
            'goal': None if self.goal is None else list(self.goal),
            'remaining_m': self.remaining(),
            'plan_points': 0 if self.plan is None else len(self.plan),
            'objects': objects,
            'objects_age': None if self.objects_at is None else max(now - self.objects_at, 0.0),
            'selected': self.query,
        }

    # drawing ---------------------------------------------------------------------------------

    def _cells(self):
        """The LiDAR and Reachy layers as one small image, one pixel per cell, y up."""
        logodds = self.lidar.logodds
        occupied = np.clip((1.0 / (1.0 + np.exp(-logodds)) - 0.5) / 0.25, 0.0, 1.0)
        cells = (np.asarray(FREE, dtype=float) * (1 - occupied[..., None]) +
                 np.asarray(DARK, dtype=float) * occupied[..., None])
        cells[logodds == 0.0] = UNSEEN
        if self.memory is not None:
            self._overlay_reachy(cells)
        return cells

    def _overlay_reachy(self, cells):
        """Tint what Reachy has seen, inside the arena only."""
        gx, gy = self.grid_offset
        ny, nx = self.memory.shape
        ax0, ay0 = self.pad, self.pad
        ax1, ay1 = ax0 + self.arena_cells[0], ay0 + self.arena_cells[1]
        x0, x1 = max(gx, ax0), min(gx + nx, ax1)
        y0, y1 = max(gy, ay0), min(gy + ny, ay1)
        if x0 >= x1 or y0 >= y1:
            return
        grid = (slice(y0 - gy, y1 - gy), slice(x0 - gx, x1 - gx))
        region = cells[y0:y1, x0:x1]
        memory, latest = self.memory[grid], self.latest[grid]
        _blend(region, memory == 0, AQUA, 0.12)
        _blend(region, (memory == 100) & (latest != 100), ORANGE, 0.3)
        _blend(region, latest == 100, ORANGE, 0.6)

    def _draw_grid_lines(self, img):
        """A 0.5 m grid that only lightens: it shows on white and never cuts a dark cell."""
        lines = np.zeros(img.shape[:2], dtype=bool)
        for x in np.arange(math.ceil(self.x0 / 0.5) * 0.5, self.x1 + 1e-9, 0.5):
            lines[:, min(self.to_pixel(x, 0)[0], self.width - 1)] = True
        for y in np.arange(math.ceil(self.y0 / 0.5) * 0.5, self.y1 + 1e-9, 0.5):
            lines[min(self.to_pixel(0, y)[1], self.height - 1), :] = True
        img[lines] = np.minimum(img[lines], UNSEEN)

    def _draw_arena(self, img):
        cv2.rectangle(img, self.to_pixel(0, self.arena[1]), self.to_pixel(*self.arena), GRAY, 1, AA)
        px, py = self.to_pixel(self.x0 + 0.1, self.y0 + 0.12)
        cv2.line(img, (px, py), (px + int(self.scale), py), DARK, 1, AA)
        for end in (px, px + int(self.scale)):
            cv2.line(img, (end, py - 4), (end, py + 4), DARK, 1, AA)
        cv2.putText(img, '1 m', (px + int(self.scale) // 2 - 12, py - 8), FONT, 0.45, GRAY, 1, AA)

    def _draw_scene(self, img):
        for box in self.scene_boxes:
            x0, y0 = box['cx'] - box['w'] / 2, box['cy'] - box['h'] / 2
            corners = [(x0, y0), (x0 + box['w'], y0), (x0 + box['w'], y0 + box['h']),
                       (x0, y0 + box['h']), (x0, y0)]
            _dashed(img, self._pixels(corners).tolist(), DARK, 1, 4, 3)
        for tag_id, x, y in self.anchors:
            px, py = self.to_pixel(x, y)
            cv2.rectangle(img, (px - 4, py - 4), (px + 4, py + 4), GRAY, -1, AA)
            cv2.putText(img, f'tag {tag_id}', (px + 8, py - 6), FONT, 0.4, GRAY, 1, AA)

    def _draw_reachy(self, img, now):
        if self.camera is None:
            return
        stamp, x, y, yaw = self.camera
        fresh = now - stamp <= STALE
        color = AQUA if fresh else GRAY
        half = self.view / 2
        if yaw is not None:                                  # None: only where it stands is known
            if fresh:
                fan = [_ray(x, y, yaw + a) for a in np.linspace(-half, half, 12)]
                overlay = img.copy()
                cv2.fillPoly(overlay, [self._pixels([(x, y)] + fan)], AQUA, AA)
                cv2.addWeighted(overlay, 0.10, img, 0.90, 0, img)
            for sign in (-1, 1):
                cv2.line(img, self.to_pixel(x, y), self.to_pixel(*_ray(x, y, yaw + sign * half)),
                         color, 1, AA)
        px, py = self.to_pixel(x, y)
        off = not (0 <= px < self.width and 0 <= py < self.height)
        if off:                                              # the camera stands outside the picture
            px, py = min(max(px, 8), self.width - 9), min(max(py, 8), self.height - 9)
        cv2.circle(img, (px, py), 7, FREE, -1, AA)
        cv2.circle(img, (px, py), 5, color, -1, AA)
        label = 'Reachy (off map)' if off else 'Reachy'
        width = cv2.getTextSize(label, FONT, 0.45, 1)[0][0]
        cv2.putText(img, label, (min(max(px - 20, 4), self.width - width - 4),
                                 py + 24 if py + 24 < self.height - 4 else py - 14),
                    FONT, 0.45, DARK, 1, AA)                 # off the wedge

    def _draw_objects(self, img, objects):
        """Detections: a diamond per object (no other layer has one), the footprint when it is
        known, and the name, confidence and position in ink beside it. What matches the search gets
        a big ink ring and bold, underlined text."""
        marked = [(o, matches(o['label'], self.query)) for o in objects]
        for obj, _ in marked:
            if obj['width'] and obj['depth']:
                x, y = obj['x'], obj['y']
                half = (obj['width'] / 2, obj['depth'] / 2)
                cv2.rectangle(img, self.to_pixel(x - half[0], y + half[1]),
                              self.to_pixel(x + half[0], y - half[1]), CRIMSON, 1, AA)
        for obj, selected in sorted(marked, key=lambda pair: pair[1]):      # matches on top
            edge = 18 if selected else 12
            px, py = self.to_pixel(obj['x'], obj['y'])
            px = min(max(px, edge), self.width - edge - 1)                  # off the picture:
            py = min(max(py, edge), self.height - edge - 1)                 # pinned to its border
            if selected:
                _diamond(img, (px, py), 15, FREE, 5)
                _diamond(img, (px, py), 15, DARK, 2)
            _diamond(img, (px, py), 9, FREE)
            _diamond(img, (px, py), 7, CRIMSON)
            name = obj['label'] if obj['confidence'] is None else \
                f"{obj['label']} {obj['confidence']:.2f}"
            lines = [name, f"({obj['x']:.2f}, {obj['y']:.2f})"]
            thick = 2 if selected else 1
            sizes = [cv2.getTextSize(t, FONT, 0.45, thick)[0] for t in lines]
            reach = max(w for w, _ in sizes)
            gap = 20 if selected else 14
            if obj['width']:                                  # beside the footprint, not in it
                gap = max(gap, int(obj['width'] / 2 * self.scale) + 6)
            left = px + gap if px + gap + reach < self.width - 4 else px - gap - reach
            top = min(max(py - 2, 14), self.height - 22)
            for i, text in enumerate(lines):
                at = (left, top + 15 * i)
                cv2.putText(img, text, at, FONT, 0.45, FREE, thick + 2, AA)     # a halo for walls
                cv2.putText(img, text, at, FONT, 0.45, DARK, thick, AA)
            if selected:
                cv2.line(img, (left, top + 2), (left + sizes[0][0], top + 2), DARK, 1, AA)

    def _draw_robot_layers(self, img):
        for x, y in self.fixes:
            cv2.circle(img, self.to_pixel(x, y), 2, YELLOW, -1, AA)
        for trail, color, thickness in ((self.truth_trail, GREEN, 1), (self.ekf_trail, BLUE, 2)):
            if len(trail) > 1:
                cv2.polylines(img, [self._pixels(trail)], False, color, thickness, AA)
        if len(self.odom_trail) > 1:
            _dashed(img, self._pixels(self.odom_trail).tolist(), GRAY, 1)
        if self.plan is not None and len(self.plan) > 1:
            cv2.polylines(img, [self._pixels(self.plan)], False, MAGENTA, 2, AA)
        if self.goal is not None:
            px, py = self.to_pixel(*self.goal)
            cv2.circle(img, (px, py), 8, MAGENTA, 2, AA)
            cv2.drawMarker(img, (px, py), MAGENTA, cv2.MARKER_CROSS, 10, 2, AA)
        for px, py in self._pixels(self.scan_points):
            cv2.circle(img, (int(px), int(py)), 2, VIOLET, -1, AA)
        if self.pose is not None:
            x, y, yaw = self.pose
            centre = self.to_pixel(x, y)
            radius = max(4, int(round(self.robot_radius * self.scale)))
            cv2.circle(img, centre, radius + 2, FREE, -1, AA)
            cv2.circle(img, centre, radius, BLUE, -1, AA)
            nose = (centre[0] + int(round(radius * math.cos(yaw))),
                    centre[1] - int(round(radius * math.sin(yaw))))
            cv2.line(img, centre, nose, FREE, 2, AA)

    def _legend(self):
        """(label, drawing) per layer, in the order of the picture, bottom to top."""
        yield 'LiDAR occupied', ('square', DARK)
        yield 'LiDAR free', ('square', FREE)
        yield 'not seen', ('square', UNSEEN)
        yield 'Reachy sees blocked', ('square', _tint(ORANGE, 0.6))
        yield 'Reachy sees free', ('square', _tint(AQUA, 0.12))
        yield 'Reachy view', ('wedge', AQUA)
        yield 'camera fixes', ('dot', YELLOW)
        yield 'EKF pose and trail', ('line', BLUE)
        yield 'odometry only', ('dashes', GRAY)
        if self.truth_trail:
            yield 'ground truth', ('line', GREEN)
        yield 'plan and goal', ('plan', MAGENTA)
        yield 'LiDAR hits now', ('dot', VIOLET)
        yield 'Detected object (YOLO)', ('diamond', CRIMSON)

    def _draw_panel(self, canvas, now, objects, thumbnail):
        left = self.width + 16
        cv2.putText(canvas, "Field map: LiDAR + Reachy's vision", (left, 28), FONT, 0.5, DARK, 1,
                    AA)
        y = 58
        for label, (kind, color) in self._legend():
            x0, mid = left, y - 4
            if kind == 'square':
                cv2.rectangle(canvas, (x0, y - 11), (x0 + 22, y + 3), color, -1)
                cv2.rectangle(canvas, (x0, y - 11), (x0 + 22, y + 3), GRAY, 1)
            elif kind == 'wedge':
                triangle = np.array([(x0, mid), (x0 + 22, y - 12), (x0 + 22, y + 4)], np.int32)
                cv2.fillPoly(canvas, [triangle], _tint(AQUA, 0.25), AA)
                cv2.line(canvas, (x0, mid), (x0 + 22, y - 12), color, 1, AA)
                cv2.line(canvas, (x0, mid), (x0 + 22, y + 4), color, 1, AA)
            elif kind == 'dot':
                cv2.circle(canvas, (x0 + 11, mid), 3, color, -1, AA)
            elif kind == 'diamond':
                _diamond(canvas, (x0 + 11, mid), 7, color)
            elif kind == 'dashes':
                _dashed(canvas, [(x0, mid), (x0 + 22, mid)], color, 1)
            elif kind == 'plan':
                cv2.line(canvas, (x0, mid), (x0 + 12, mid), color, 2, AA)
                cv2.circle(canvas, (x0 + 17, mid), 4, color, 1, AA)
            else:
                cv2.line(canvas, (x0, mid), (x0 + 22, mid), color, 2 if color == BLUE else 1, AA)
            cv2.putText(canvas, label, (x0 + 32, y), FONT, 0.45, DARK, 1, AA)
            y += 24
        y += 12
        lines = [f't = {now:.1f} s', self._pose_text(), self._fix_text(now),
                 f'LiDAR occupied cells: {int(self.lidar.occupied().sum())}']
        for line in lines:
            cv2.putText(canvas, line, (left, y), FONT, 0.45, GRAY, 1, AA)
            y += 20
        cv2.putText(canvas, f'Objects: {len(objects)}', (left, y), FONT, 0.45, GRAY, 1, AA)
        y += 20
        for obj in sorted(objects, key=lambda o: not matches(o['label'], self.query))[:6]:
            text = f"{obj['label'][:18]}  ({obj['x']:.2f}, {obj['y']:.2f})"
            cv2.putText(canvas, text, (left, y), FONT, 0.45,
                        DARK if matches(obj['label'], self.query) else GRAY, 1, AA)
            y += 20
        if thumbnail:
            self._draw_image(canvas, now, left, y)

    def _pose_text(self):
        if self.pose is None:
            return 'EKF pose: none yet'
        x, y, yaw = self.pose
        return f'EKF pose: x={x:.2f} y={y:.2f} yaw={math.degrees(yaw):.0f} deg'

    def _fix_text(self, now):
        if self.fix_now is None:
            return 'camera fix: none yet'
        return f'camera fix: {max(now - self.fix_now, 0.0):.1f} s ago'

    def _draw_image(self, canvas, now, left, top):
        if self.image is None or now - self.image[0] > STALE:
            return
        photo = self.image[1]
        room_w, room_h = PANEL_WIDTH - 32, canvas.shape[0] - top - 12
        factor = min(room_w / photo.shape[1], room_h / photo.shape[0])
        if factor * photo.shape[0] < 40:
            return
        size = (max(1, int(photo.shape[1] * factor)), max(1, int(photo.shape[0] * factor)))
        canvas[top:top + size[1], left:left + size[0]] = cv2.resize(photo, size,
                                                                    interpolation=cv2.INTER_AREA)

    def render(self, now, thumbnail=True):
        """The picture, uint8 BGR: the map on the left and the legend and status on the right.
        `thumbnail=False` leaves Reachy's camera image out: the web page shows it by itself."""
        cells = np.clip(self._cells(), 0, 255).astype(np.uint8)
        img = cv2.resize(cells[::-1], (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        self._draw_grid_lines(img)
        self._draw_arena(img)
        self._draw_scene(img)
        self._draw_reachy(img, now)
        self._draw_robot_layers(img)
        objects = self._live_objects(now)
        self._draw_objects(img, objects)
        canvas = np.empty((max(self.height, MIN_HEIGHT), self.width + PANEL_WIDTH, 3), np.uint8)
        canvas[:] = BACKGROUND
        canvas[:self.height, :self.width] = img
        self._draw_panel(canvas, now, objects, thumbnail)
        return canvas
