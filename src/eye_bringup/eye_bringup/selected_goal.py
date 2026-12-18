"""Operator goals for home and a specific detection. No raw waypoint input from the web.

The named-object driver is asked to stop and must report idle before we send a
world goal. The normal planner, controller, localization and LiDAR checks still apply.
"""
import math

from eye_perception.object_goal import GoalPicker


class SelectedGoal:
    def __init__(self, label, near, now, radius):
        self.label = label
        self.near = near                   # None means the start of this run
        self.created = now
        self.ready = False
        self.picker = GoalPicker(robot_radius=radius)
        self.picker.set_target(label)
        self.xy = None
        self.state = 'searching'
        self.message = 'Waiting for the previous search to stop.'

    def status(self):
        return dict(target=self.label, state=self.state, message=self.message,
                    object=self.near, goal=self.xy)

    def advance(self, now, robot, home, objects, send):
        if self.state in ('arrived', 'failed'):
            return
        if self.xy is not None:
            if robot is not None and (math.dist(robot, self.xy) <= 0.03 if self.near is None
                                      else self.picker.check_arrival(robot)):
                self.state, self.message = 'arrived', f'Reached {self.label}.'
            return
        if now - self.created > 8:
            self.state, self.message = 'failed', "I couldn't confirm the destination. Please try again."
            return
        if not self.ready or robot is None:
            return
        if self.near is None:
            if home is None:
                return
            if math.dist(robot, home) <= 0.03:
                self.state, self.message = 'arrived', "I'm already at the start."
                return
            self.xy = home
        else:
            # Each call with objects represents one distinct detector frame, not a page refresh.
            if objects is None:
                return
            self.message = f'Checking the selected {self.label}.'
            hits = [o for o in objects if o['label'].lower() == self.label
                    and (o.get('confidence') or 0.) >= self.picker.min_confidence
                    and math.dist(self.near, (o['x'], o['y'])) <= self.picker.stable_radius]
            if len(hits) != 1:
                self.picker.set_target(self.label)
                return
            hit = dict(hits[0], radius=hits[0].get('radius') or 0.)
            self.xy = self.picker.update(now, [hit], robot)
            if self.picker.arrived:
                self.state, self.message = 'arrived', f'Already next to the {self.label}.'
                return
            if self.xy is None:
                return
            self.near = self.picker.lock[:2]
        self.state = 'found'
        self.message = 'Returning to the start.' if self.near is None else f'Heading to the {self.label}.'
        send(self.xy)
