"""Objects YOLO saw, kept on the map for a while after the last sighting. Pure Python, no ROS.

Before, a YOLO obstacle was dropped 2 s after its last sighting. On 2026-12-09 the TurtleBot drove
between Reachy and a phone on the floor, the phone dropped off the map, and the robot ran it over
(a phone is far below the LiDAR). Now an object stays `hold` seconds (20) after it was last seen,
long enough for the robot to drive past it. It goes sooner if the robot is standing on its spot
(then it was moved).

A detection seen only once is a likely misread (a "dining table" in an empty corner): it is on the
map at once, like before, but dropped if it isn't seen again within `confirm_window` seconds.

    memory = ObstacleMemory()
    memory.update(stamp, fresh, robot_xy)      # once per YOLO run
    memory.obstacles()                         # what goes on the map
"""
import math


class ObstacleMemory:

    def __init__(self, hold=20.0, confirm=2, confirm_window=5.0, match_radius=0.15,
                 robot_radius=0.15, robot_body=0.08):
        self.hold = hold                    # s an object stays after it was last seen
        self.confirm = confirm              # sightings that make it a real object, not a misread
        self.confirm_window = confirm_window
        self.match_radius = match_radius    # m, a sighting this close to a kept object is that object
        self.robot_radius = robot_radius    # m, sightings this close to the robot are the robot
        self.robot_body = robot_body        # m, a bit under the TurtleBot's 0.105 m, for pose error
        self.entries = []                   # dicts: obs, first, last, seen

    def update(self, stamp, fresh, robot_xy=None):
        """One YOLO run: `fresh` are its obstacles (with .xyz)."""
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
                self.entries.append({'obs': f, 'first': stamp, 'last': stamp, 'seen': 1})
                matched.add(len(self.entries) - 1)
            else:
                e = self.entries[best]
                e['obs'], e['last'], e['seen'] = f, stamp, e['seen'] + 1
                matched.add(best)
        kept = []
        for e in self.entries:
            if e['seen'] < self.confirm and stamp - e['first'] > self.confirm_window:
                continue                                  # seen once, never again: a misread
            if stamp - e['last'] > self.hold:
                continue                                  # not seen for `hold` seconds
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
