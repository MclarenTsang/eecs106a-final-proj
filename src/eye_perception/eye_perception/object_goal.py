"""Pick a drive-to point in front of a named object, from YOLO detections (no ROS here).

The operator names a class ("bottle"). GoalPicker watches the detections on /eye/objects, waits
until the object's position holds steady over a few frames, then gives a goal on the line from
the object to the robot, where the robot's front is `standoff` metres short of the object's edge
(the robot's centre is `robot_radius` further back).
object_goal_node.py does the topics.
"""
import math
from statistics import median


class GoalPicker:

    def __init__(self, standoff=0.02, min_confidence=0.45, stable_count=3, stable_radius=0.15,
                 window=5.0, move_threshold=0.25, seen_window=5.0, robot_radius=0.105,
                 arrive_slack=0.04):
        self.standoff = standoff
        self.arrive_slack = arrive_slack    # m past the standoff that still counts as arrived
        self.robot_radius = robot_radius
        self.min_confidence = min_confidence
        self.stable_count = stable_count
        self.stable_radius = stable_radius
        self.window = window
        self.move_threshold = move_threshold
        self.seen_window = seen_window
        self.target = ''
        self.last_seen = {}                 # {label: stamp last detected}, kept across targets
        self.now = None                     # newest stamp given to update()
        self._reset()

    def _reset(self):
        self.sightings = []                 # [(stamp, x, y, radius)] of the target
        self.lock = None                    # (x, y, radius) once the position held steady
        self.reference = None               # (x, y) the last goal was computed for
        self.goal = None                    # (x, y) of the last goal sent
        self.sent = False                   # a goal has been published for this target
        self.arrived = False                # robot already within reach of the object
        self.no_robot = False               # located, but no robot position to aim from
        self.done_gap = None                # m from the robot's front to the object once it got there

    def set_target(self, name):
        """Start looking for `name` ('' stops). True if a goal had been sent for the old target."""
        sent = self.sent
        self.target = (name or '').strip().lower()
        self._reset()
        return sent

    def update(self, stamp, objects, robot_xy):
        """Take one /eye/objects message. Returns a goal (x, y) to publish now, or None."""
        self.now = stamp
        for obj in objects:
            self.last_seen[str(obj['label']).lower()] = stamp
        if not self.target:
            return None
        best = None
        for obj in objects:
            if (str(obj['label']).lower() == self.target
                    and obj['confidence'] >= self.min_confidence
                    and (best is None or obj['confidence'] > best['confidence'])):
                best = obj
        if best is not None:
            self.sightings.append((stamp, best['x'], best['y'], best.get('radius', 0.0)))
        self.sightings = [s for s in self.sightings if stamp - s[0] <= self.window]
        located = self._locate()
        if located is not None:
            self.lock = located
        if self.lock is None:
            return None
        x, y, radius = self.lock
        if (self.reference is not None
                and math.hypot(x - self.reference[0], y - self.reference[1]) <= self.move_threshold):
            return None
        if robot_xy is None:
            self.no_robot = True
            return None
        self.no_robot = False
        self.reference = (x, y)
        reach = radius + self.robot_radius + self.standoff
        dx, dy = robot_xy[0] - x, robot_xy[1] - y
        dist = math.hypot(dx, dy)
        if dist <= reach:
            self.arrived = True
            self.goal = None
            return None
        self.arrived = False
        self.sent = True
        self.done_gap = None
        self.goal = (x + dx / dist * reach, y + dy / dist * reach)
        return self.goal

    def check_arrival(self, robot_xy):
        """True once, when the robot gets to the object after a goal was sent for it."""
        if not self.sent or self.lock is None or robot_xy is None or self.done_gap is not None:
            return False
        x, y, radius = self.lock
        gap = math.hypot(robot_xy[0] - x, robot_xy[1] - y) - radius - self.robot_radius
        if gap > self.standoff + self.arrive_slack:
            return False
        self.done_gap = gap
        return True

    def _locate(self):
        if len(self.sightings) < self.stable_count:
            return None
        mx = median(s[1] for s in self.sightings)
        my = median(s[2] for s in self.sightings)
        if any(math.hypot(s[1] - mx, s[2] - my) > self.stable_radius for s in self.sightings):
            return None
        return mx, my, median(s[3] for s in self.sightings)

    def status(self):
        """The dict for /eye/goal_status."""
        seen = sorted(label for label, t in self.last_seen.items()
                      if self.now is not None and self.now - t <= self.seen_window)
        state, message = 'idle', 'Not looking for anything.'
        if self.target:
            name = self.target
            if self.done_gap is not None:
                state = 'arrived'
                message = (f'Success! The robot made it to the {name}, '
                           f'{max(0.0, self.done_gap) * 100:.0f} cm from it.')
            elif self.goal is not None:
                state = 'found'
                message = (f'Found {name} at ({self.lock[0]:.2f}, {self.lock[1]:.2f}). '
                           f'Goal set {self.standoff:.2f} m short of it.')
            elif self.arrived:
                state, message = 'found', f'Already next to the {name}.'
            elif self.no_robot:
                state = 'searching'
                message = f"Found {name}, but the robot's position is not known yet."
            elif self.sightings:
                state = 'searching'
                message = f'Looking for {name}. Seen it, waiting for a steady position.'
            else:
                state, message = 'searching', f'Looking for {name}. Not seen yet.'
        return {'target': self.target, 'state': state, 'message': message, 'seen': seen,
                'object': None if self.lock is None or not self.target
                else [round(self.lock[0], 3), round(self.lock[1], 3)],
                'goal': None if self.goal is None
                else [round(self.goal[0], 3), round(self.goal[1], 3)]}
