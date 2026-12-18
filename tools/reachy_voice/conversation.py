"""One brief conversation, held in memory only. No transcript is used as a motion command."""
import math
import re

from reachy_voice import commands

WINDOW = 12.0
REFERENCE = re.compile(r"(?:go|drive|move|head|navigate) (?:over )?to (?:it|that|that one)")
QUESTION = re.compile(r"(?:where(?:'s| is)|how far(?: away)? is) (?:it|that|that one)")
SIDE = re.compile(r"(?:(?:the )?one (?:on|to) )?(?:the )?(left|right|closest|nearest|leftmost|rightmost)(?: one)?")
QUESTIONS = {'list', 'list_all', 'count', 'where', 'closest', 'status', 'thanks', 'help', 'intro'}


def xy(obj):
    return obj['x'], obj['y']


class Conversation:
    def __init__(self):
        self.clear()

    def clear(self):
        self.until = -math.inf
        self.forget()

    def forget(self):
        self.label = self.point = self.pending = self.map_time = None

    def focus(self, state, obj):
        self.forget()
        if obj:
            self.label = obj['label'].lower()
            self.point = xy(obj)
            self.map_time = state.get('time')

    def clarify(self, state, label, choices, action):
        """Freeze the perspective at question time. A moving camera must not swap the answers."""
        self.forget()
        self.label = label
        self.map_time = state.get('time')
        cam = state.get('camera') or {}
        camera = (all(isinstance(cam.get(k), (int, float)) and math.isfinite(cam[k])
                      for k in ('x', 'y', 'yaw')) and cam.get('age', 0.) <= 2.)

        def rightward(obj):
            if not camera:
                return obj['x']
            bearing = math.atan2(obj['y'] - cam['y'], obj['x'] - cam['x'])
            return math.remainder(cam['yaw'] - bearing, math.tau)

        ordered = sorted(choices, key=rightward)
        coords = [rightward(o) for o in ordered]
        options = {}
        if coords[1] - coords[0] > .03:
            options['left'] = xy(ordered[0])
        if coords[-1] - coords[-2] > .03:
            options['right'] = xy(ordered[-1])
        self.pending = action, options, [xy(o) for o in choices]
        prefix = f'I see {commands.count_phrase(label, len(choices))}. '
        if len(options) != 2:
            return prefix + "I can't tell left from right. Say closest to pick the nearest one."
        pair = 'left or right' if len(choices) == 2 else 'leftmost, rightmost or closest'
        return prefix + f"Which one, {pair}" + ("?" if camera else " on the map?")

    def parse(self, text, require_wake, now):
        if now > self.until:
            self.clear()
        cmd = commands.parse(text, require_wake)
        if cmd.kind == 'stop':
            self.clear()
            return cmd
        words, woke = commands.strip_wake(commands.normalise(text))
        plain = commands.clean_target(words)
        if woke or not require_wake or now <= self.until:
            side = SIDE.fullmatch(plain)
            if side and self.pending:
                return commands.Command('choose', side[1].replace('most', ''), words)
            if REFERENCE.fullmatch(plain) and (self.label or woke or not require_wake):
                return commands.Command('refer', 'go', words)
            if QUESTION.fullmatch(plain):
                return commands.Command('refer', 'where', words)
            if cmd.kind == 'none' and words:
                follow = commands.parse(text, False)
                if follow.kind in QUESTIONS:
                    cmd = follow
        return cmd

    def resolve(self, cmd, state, objects, robot):
        """Resolve a reply against live detections, never against the label alone."""
        if self.map_time is not None and state.get('time', self.map_time) < self.map_time:
            return None, None
        action, point = cmd.target, self.point
        if cmd.kind == 'choose':
            action, options, points = self.pending
            if cmd.target in ('nearest', 'closest'):
                if robot is None:
                    return None, None
                point = min(points, key=lambda p: math.dist(p, robot))
            else:
                point = options.get(cmd.target)
        if point is None:
            return None, None
        matches = [o for o in objects if math.dist(xy(o), point) <= .15]
        return (action, matches[0]) if len(matches) == 1 else (None, None)
