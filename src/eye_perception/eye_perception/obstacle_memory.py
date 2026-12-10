"""Objects YOLO saw, kept on the map until Reachy sees their spot empty. Pure Python, no ROS.

Before, a YOLO obstacle was dropped 2 s after its last sighting. On 2026-12-09 the TurtleBot drove
between Reachy and a phone on the floor, the phone dropped off the map, and the robot ran it over
(a phone is far below the LiDAR). Now an object stays until Reachy has looked at its spot
`forget_misses` YOLO runs in a row, with the spot in the picture and nothing in the way, and found
nothing there. Something that is hidden (by the robot or another object) or out of the picture is
kept however long that lasts, unless the robot is standing on its spot: then it was moved.

A detection seen only once is a likely misread (a "dining table" in an empty corner): it is on the
map at once, like before, but dropped if it isn't seen again within `confirm_window` seconds.

    memory = ObstacleMemory()
    memory.update(stamp, fresh, clear_view)     # once per YOLO run
    memory.obstacles()                          # what goes on the map

`clear_view(obstacle, others)` says whether Reachy would see this obstacle right now (in the
picture, nothing in front of it). See `in_clear_view` for the one perception_node uses.
"""
import math

import numpy as np


class ObstacleMemory:

    def __init__(self, forget_misses=5, confirm=2, confirm_window=5.0, match_radius=0.15,
                 robot_radius=0.15, robot_body=0.08):
        self.forget_misses = forget_misses  # clear looks in a row with nothing there before forgetting
        self.confirm = confirm              # sightings that make it a real object, not a misread
        self.confirm_window = confirm_window
        self.match_radius = match_radius    # m, a sighting this close to a kept object is that object
        self.robot_radius = robot_radius    # m, sightings this close to the robot are the robot
        self.robot_body = robot_body        # m, a bit under the TurtleBot's 0.105 m, for pose error
        self.entries = []                   # dicts: obs, first, seen, misses

    def update(self, stamp, fresh, clear_view, robot_xy=None):
        """One YOLO run: `fresh` are its obstacles (with .xyz), `clear_view(obs, others) -> bool`."""
        matched = set()
        for f in fresh:
            if robot_xy is not None and math.hypot(f.xyz[0] - robot_xy[0],
                                                   f.xyz[1] - robot_xy[1]) < self.robot_radius:
                continue                                  # YOLO calling the TurtleBot something
            best, best_d = None, self.match_radius
            for k, e in enumerate(self.entries):
                d = math.hypot(e['obs'].xyz[0] - f.xyz[0], e['obs'].xyz[1] - f.xyz[1])
                if k not in matched and d <= best_d:
                    best, best_d = k, d
            if best is None:
                self.entries.append({'obs': f, 'first': stamp, 'seen': 1, 'misses': 0})
                matched.add(len(self.entries) - 1)
            else:
                e = self.entries[best]
                e['obs'], e['seen'], e['misses'] = f, e['seen'] + 1, 0
                matched.add(best)
        kept = []
        for k, e in enumerate(self.entries):
            if k not in matched:
                others = [o['obs'] for j, o in enumerate(self.entries) if j != k]
                if clear_view(e['obs'], others):
                    e['misses'] += 1
            if e['seen'] < self.confirm and stamp - e['first'] > self.confirm_window:
                continue                                  # seen once, never again: a misread
            if e['misses'] >= self.forget_misses:
                continue                                  # looked at its spot, nothing there
            if robot_xy is not None and math.hypot(
                    e['obs'].xyz[0] - robot_xy[0], e['obs'].xyz[1] - robot_xy[1]) \
                    < self.robot_body + footprint_radius(e['obs']):
                continue                                  # the robot is standing on its spot
            kept.append(e)
        self.entries = kept

    def obstacles(self):
        return [e['obs'] for e in self.entries]


def footprint_radius(obs):
    return 0.5 * max(getattr(obs, 'width_m', 0.0), getattr(obs, 'depth_m', 0.0), 0.05)


def in_clear_view(obs, others, T_world_cam, K, image_size, robot_xy=None, robot_radius=0.12,
                  edge=10):
    """Whether Reachy's camera would see `obs` now: its floor point and its centre are inside the
    picture (`edge` px in from the border), and neither the robot nor a nearer remembered object
    sits on the line from the camera to it (seen from above, so a short thing in front of a tall
    one also counts as in the way: that only keeps an object longer)."""
    T_cam_world = np.linalg.inv(T_world_cam)
    w, h = image_size
    for p in (obs.contact_xyz, obs.xyz):
        q = T_cam_world[:3, :3] @ np.asarray(p, dtype=float) + T_cam_world[:3, 3]
        if q[2] <= 0.0:
            return False
        u, v = K[0, 0] * q[0] / q[2] + K[0, 2], K[1, 1] * q[1] / q[2] + K[1, 2]
        if not (edge <= u < w - edge and edge <= v < h - edge):
            return False
    cam = np.asarray(T_world_cam[:2, 3], dtype=float)
    target = np.asarray(obs.xyz[:2], dtype=float)
    ray = target - cam
    length = float(np.hypot(*ray))
    if length < 1e-6:
        return True
    ray /= length
    blockers = [(np.asarray(o.xyz[:2], dtype=float), footprint_radius(o)) for o in others]
    if robot_xy is not None:
        blockers.append((np.asarray(robot_xy, dtype=float), robot_radius))
    for centre, radius in blockers:
        along = float((centre - cam) @ ray)
        if not 0.0 < along < length:
            continue                                      # behind the camera or past the object
        d = centre - cam
        across = abs(float(ray[0] * d[1] - ray[1] * d[0]))
        if across < radius + footprint_radius(obs):
            return False
    return True
