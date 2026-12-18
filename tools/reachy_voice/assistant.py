"""What to do and what to answer for each sentence. No audio and no network here.

    bot = Assistant(page)                    # page: Dashboard, or anything with state() / drive()
    bot.handle('Eve, go to the bottle')   # -> "Going to the bottle." (and sends the goal)
    bot.tick(now)                            # -> "I've spotted the bottle." or None

While a goal is active, tick() turns object_goal_node's status (/eye/goal_status, on the page as
goal_status) into short spoken updates: found, arrived, lost. They are kept short because the
voice tool ignores the microphones while Eve talks.

The wake word said on its own ("Eve." ... "go to the bottle") wakes it for WAKE_WINDOW s, so a
pause after the name doesn't lose the command. It says nothing back then (it would talk over you).
"""
import collections
import math
import time

from reachy_voice import commands
from reachy_voice.conversation import Conversation, WINDOW
from reachy_voice.dashboard import DashboardError
from reachy_voice.volume import STEP, VolumeError

NOT_SEEN_AFTER = 20.0    # s searching before saying it still can't see the object
WAKE_WINDOW = 6.0        # s after a lone wake word that the next sentence needs none
OFFER_WINDOW = 8.0       # s after "Do you want to hear what I can do?" that a plain yes or no counts
SEEN_WINDOW = 5.0        # s of YOLO runs that "what do you see" and "list all" look back over
SEEN_SHARE = 0.5         # an object counts if it was in at least this share of those runs


def spoken_error(err):
    """A short line to say for a field map error; the full one is printed."""
    text = str(err)
    if text.startswith('selection unavailable'):
        return 'Please update the field map and enable driving.'
    if text.startswith('driving is off'):
        return 'Driving is turned off on the field map.'
    return "I can't reach the field map."


def position(obj):
    if not isinstance(obj, dict):
        return None
    xy = (obj.get('x'), obj.get('y'))
    return xy if all(isinstance(x, (int, float)) and math.isfinite(x) for x in xy) else None


def robot_position(state):
    if 'pose_age' in state and (state['pose_age'] is None or state['pose_age'] > 2.):
        return None
    return position(state.get('robot'))


def objects_in(state, label=None):
    return [o for o in state.get('objects') or [] if o.get('label') and position(o) is not None
            and (label is None or str(o['label']).lower() == label)]


BATTERY_LOW = 11.2      # V: below this Eve says WALL-E needs charging (12.4 V is about full)
BATTERY_OK = 11.5       # V: back above this (charged) and the warning can come again
BATTERY_EMPTY = 11.0    # V: about where the TurtleBot gives up
BATTERY_FULL = 12.4
CHARGE_MINUTES = 150    # roughly, from empty to full on the TurtleBot's charger
BATTERY_REPEAT = 600.0  # s between reminders while it stays low


def battery_left(volts):
    """Roughly how full, 0-1, from the voltage alone. A guide, not a gauge."""
    return max(0.0, min(1.0, (volts - BATTERY_EMPTY) / (BATTERY_FULL - BATTERY_EMPTY)))


def charge_time(volts):
    """'about 2 hours' / 'about 40 minutes' to charge from `volts` to full (a rough guess)."""
    minutes = (1.0 - battery_left(volts)) * CHARGE_MINUTES
    if minutes >= 90:
        hours = round(minutes / 30) / 2
        return f"about {hours:g} hours"
    return f"about {max(10, round(minutes / 10) * 10)} minutes"


SIDE_ANGLE = 0.15       # rad either side of where Eve looks that still counts as "in front of me"


def side_of(state, obj):
    """'on my left', 'on my right' or 'in front of me', from Eve's view like the left/right
    question in conversation.py. None when the camera's place isn't known."""
    cam = state.get('camera') or {}
    if not all(isinstance(cam.get(k), (int, float)) and math.isfinite(cam[k]) for k in ('x', 'y', 'yaw')):
        return None
    if cam.get('age', 0.) > 2.:
        return None
    bearing = math.atan2(obj['y'] - cam['y'], obj['x'] - cam['x'])
    right = math.remainder(cam['yaw'] - bearing, math.tau)
    if abs(right) <= SIDE_ANGLE:
        return 'in front of me'
    return 'on my right' if right > 0 else 'on my left'


class Assistant:

    def __init__(self, page, require_wake=True, clock=time.monotonic, log=print, gesture=None,
                 volume=None, on_volume=None):
        self.page = page
        self.conversation = Conversation()
        self.volume = volume            # ReachyVolume, or None when Eve's daemon isn't reachable
        self.on_volume = on_volume      # told the new level, e.g. so the page's slider follows
        self.log = log
        self.gesture = gesture
        self.woken_until = None
        self.offered_until = None       # when the yes/no to the help offer stops counting
        self.last_reply = None          # for "say that again"
        self.battery_warned_at = None   # when the low-battery warning was last said
        self.require_wake = require_wake
        self.clock = clock
        self.target = None              # label being driven to
        self.sent_at = None
        self.last_state = None
        self.warned = False
        self.near = self.paused = False
        self.replan = self.last_warning = None
        self.runs = collections.deque()  # (time, objects) of recent YOLO runs

    # one sentence ------------------------------------------------------------------------------

    def _state(self):
        return self.page.state() or {}

    @staticmethod
    def _labels(state):
        return [str(o.get('label', '')).lower() for o in state.get('objects') or [] if o.get('label')]

    def remember(self, now=None):
        """Keep the latest YOLO run, so a list can use the last few seconds and not one run."""
        now = self.clock() if now is None else now
        try:
            state = self._state()
        except DashboardError:
            return {}
        self._record(state, now)
        return state

    def _record(self, state, now):
        if 'objects' not in state:
            return
        # The page shows when the run was: its time minus the objects' age. Same run, skip it.
        run = state.get('time', now) - (state.get('objects_age') or 0.0)
        if self.runs and abs(self.runs[-1][0] - run) < 0.05:
            return
        self.runs.append((run, state.get('objects') or []))
        while self.runs and run - self.runs[0][0] > SEEN_WINDOW:
            self.runs.popleft()

    def recent_objects(self):
        """Each label seen in at least SEEN_SHARE of the recent runs, with its best confidence.
        Falls back to the page's latest run when nothing has been kept yet."""
        self.remember()
        if not self.runs:
            return self._state().get('objects') or []
        seen, best = collections.Counter(), {}      # best: label -> (top confidence, that run's ones)
        for _, objects in self.runs:
            by_label = collections.defaultdict(list)
            for o in objects:
                if o.get('label'):
                    by_label[str(o['label']).lower()].append(o)
            for label, ones in by_label.items():
                seen[label] += 1
                top = max((o.get('confidence') or 0) for o in ones)
                if label not in best or top >= best[label][0]:
                    best[label] = (top, ones)
        need = SEEN_SHARE * len(self.runs)
        return [o for label, (_, ones) in best.items() if seen[label] >= need for o in ones]

    def express(self, action, angle=0.):
        if self.gesture:
            try:
                self.gesture(action, angle)
            except OSError as err:
                self.log(f'gesture skipped: {err}')

    def acknowledge(self, state, obj):
        self.conversation.focus(state, obj)
        cam = state.get('camera')
        if (position(cam) and position(obj) and cam.get('yaw') is not None
                and cam.get('age', 0) <= 2 and math.isfinite(cam['yaw'])):
            bearing = math.atan2(obj['y'] - cam['y'], obj['x'] - cam['x'])
            self.express('look', math.remainder(bearing - cam['yaw'], math.tau))
        else:
            self.express('nod')

    def handle(self, text):
        """The reply to one transcribed sentence, or None when it wasn't meant for us."""
        if commands.parse(text, self.require_wake and not self._woken()).kind == 'repeat':
            return self.last_reply or "I haven't said anything yet."
        reply = self._handle(text)
        if reply:
            self.last_reply = reply
        return reply

    def _woken(self):
        return self.woken_until is not None and self.clock() <= self.woken_until

    def _handle(self, text):
        now = self.clock()
        woken = self.woken_until is not None and now <= self.woken_until
        self.woken_until = None
        offered = self.offered_until is not None and now <= self.offered_until
        self.offered_until = None
        if offered and commands.parse(text, False).kind != 'stop':
            answer = commands.normalise(text)
            if commands.YES.search(answer):
                return commands.HELP_REPLY
            if commands.NO.search(answer):
                return 'Okay.'
        cmd = self.conversation.parse(text, self.require_wake and not woken, now)
        try:
            if cmd.kind == 'none':
                return None
            if cmd.kind == 'help' and not cmd.text and self.require_wake:
                # Just the name: take the next sentence without it, and say a short "Yes?" so
                # someone who can't see her knows she heard (the blind test, docs/demos.md).
                self.woken_until = now + WAKE_WINDOW
                self.log('heard the name only: listening for the command')
                return 'Yes?'

            if cmd.kind == 'stop':
                return self.stop()
            self.conversation.until = now + WINDOW
            if cmd.kind in ('choose', 'refer'):
                return self.follow_up(cmd)
            if cmd.kind not in ('status', 'thanks'):
                self.conversation.forget()
            if cmd.kind in ('intro', 'thanks', 'help', 'list', 'list_all', 'status', 'count'):
                self.express('nod')
            if cmd.kind == 'intro':
                return "Hi! I'm Eve, your robotic navigation assistant."
            if cmd.kind == 'thanks':
                return "You're welcome!"
            if cmd.kind == 'count':
                labels = self._labels({'objects': self.recent_objects()})
                label = commands.match_label(cmd.target, labels)
                if not label:
                    return self.missing(None, labels)
                return 'I see ' + commands.count_phrase(label, labels.count(label)) + '.'
            if cmd.kind == 'closest':
                return self.closest()
            if cmd.kind == 'nearest':
                return self.go(cmd.target, nearest=True)
            if cmd.kind == 'home':
                state = self._state()
                if not state.get('home') or robot_position(state) is None:
                    return "I need the starting point and the robot's current position first."
                self.page.navigate('home')
                self._begin('home', state)
                self.express('nod')
                return "I'm heading back to the start."
            if cmd.kind == 'help':
                return commands.HELP_REPLY
            if cmd.kind == 'list':
                return commands.list_reply(self._labels({'objects': self.recent_objects()}))
            if cmd.kind == 'list_all':
                return commands.list_all_reply(self.recent_objects())
            if cmd.kind == 'battery':
                return self.battery()
            if cmd.kind == 'volume':
                return self.set_volume(cmd.target)
            if cmd.kind == 'status':
                return self.status()
            if cmd.kind == 'where':
                return self.where(cmd.target, plural='where are ' in cmd.text)
            if cmd.kind == 'go':
                return self.go(cmd.target)
        except DashboardError as err:
            self.log(f'field map: {err}')
            return spoken_error(err)
        # Misheard or not a command: offer the list, don't read it out every time.
        self.conversation.clear()
        self.express('shake')
        self.offered_until = now + OFFER_WINDOW
        return commands.OFFER_HELP

    def set_volume(self, how):
        if self.volume is None:
            return "I can't change my volume from here."
        try:
            now = self.volume.get()
            if how == 'ask':
                return f'My volume is {now}.'
            level = {'up': now + STEP, 'down': now - STEP}.get(how)
            level = self.volume.set(int(how) if level is None else level)
        except VolumeError as err:
            self.log(f'volume: {err}')
            return "I can't change my volume right now."
        if self.on_volume is not None:
            self.on_volume(level)
        if level == now:
            return f"My volume is already {'at the top' if level == 100 else 'at the bottom' if level == 0 else level}."
        return f'Volume {level}.'

    def follow_up(self, cmd):
        memory = self.conversation
        if memory.label is None:
            return 'Which object do you mean?'
        state = self._state()
        label = memory.label
        objects = objects_in(state, label)
        robot = robot_position(state)
        action, obj = memory.resolve(cmd, state, objects, robot)
        memory.forget()
        if obj is None:
            self.express('shake')
            return f"I can't identify that {label} anymore. Please name the object again."
        if action == 'go':
            if robot is None:
                return "I don't know where the robot is yet."
            return self.drive_selected(label, state, obj)
        return self.describe(label, state, [obj])

    def missing(self, label, labels):
        thing = f'{commands.article(label)} {label}' if label else 'that'
        reply = f"I don't see {thing} right now."
        if labels:
            examples = [commands.count_phrase(name, labels.count(name))
                        for name in list(dict.fromkeys(labels))[:3]]
            reply = reply[:-1] + ', but I can see ' + commands.join_words(examples) + '.'
        return reply

    def closest(self):
        state = self._state()
        robot = robot_position(state)
        if robot is None:
            return "I don't know where the robot is yet."
        objects = objects_in(state)
        if not objects:
            return "I don't see any objects right now."
        obj = min(objects, key=lambda o: math.dist(position(o), robot))
        self.acknowledge(state, obj)
        return (f"The {obj['label']} is closest, "
                f"{math.dist(position(obj), robot):.1f} metres from the robot.")

    def drive_selected(self, label, state, obj):
        self.page.navigate(label, position(obj))
        self._begin(label, state)
        self.acknowledge(state, obj)
        return f'Going to the selected {label}.'

    def go(self, spoken, nearest=False):
        state = self._state()
        labels = self._labels(state)
        label = commands.match_label(spoken, labels)
        if label is None:
            self.express('shake')
            if not spoken:
                return 'Which object should I look for?'
            return (f"I don't know what {commands.article(spoken)} {spoken} is. "
                    'I can find things like a bottle, a cup or a laptop.')
        choices = objects_in(state, label)
        if nearest:
            robot = robot_position(state)
            if not choices:
                return self.missing(label, labels)
            if robot is None:
                return "I don't know where the robot is yet."
            obj = min(choices, key=lambda o: math.dist(position(o), robot))
            self.drive_selected(label, state, obj)
            return f'Going to the closest {label}.'
        if len(choices) > 1:
            if self.target:
                self.stop()
                self.conversation.until = self.clock() + WINDOW
            return self.conversation.clarify(state, label, choices, 'go')
        self.page.drive(label)
        self.acknowledge(state, choices[0] if len(choices) == 1 else None)
        self._begin(label, state)
        if label in labels:
            return f'Going to the {label}.'
        return self.missing(label, labels) + " I'll keep looking for it."

    def _begin(self, label, state):
        self.target, self.sent_at, self.last_state, self.warned = label, self.clock(), None, False
        self.near = self.paused = False
        self.replan, self.last_warning = state.get('replan_at'), None
        self.previous_goal = state.get('goal_status')

    def stop(self):
        self.conversation.clear()
        self.woken_until = self.offered_until = None
        self.page.drive('')
        was = self.target
        self.target = None
        if was == 'home':
            return 'Stopping. Return cancelled.'
        return f'Stopping. I will not go to the {was}.' if was else 'Stopping.'

    def where(self, spoken, plural=False):
        state = self._state()
        labels = self._labels(state)
        label = commands.match_label(spoken, labels)
        objects = objects_in(state, label)
        if label is None or not objects:
            return self.missing(label, labels)
        if len(objects) > 1 and not plural:
            return self.conversation.clarify(state, label, objects, 'where')
        return self.describe(label, state, objects)

    def describe(self, label, state, objects):
        robot = robot_position(state)
        if robot is None:
            o = objects[0]
            self.acknowledge(state, o)
            return f"The {label} is at x {o['x']:.1f}, y {o['y']:.1f} metres."
        nearest = min(objects, key=lambda o: math.dist(position(o), robot))
        self.acknowledge(state, nearest)
        gap = math.dist(position(nearest), robot)
        more = f' There are {len(objects)} of them; that is the nearest.' if len(objects) > 1 else ''
        side = side_of(state, nearest)
        side = f' {side},' if side else ''
        return f'The {label} is{side} {gap:.1f} metres from the robot.{more}'

    def status(self):
        state = self._state()
        goal = state.get('goal_status')
        if goal and goal.get('target'):
            if goal.get('state') == 'found':
                if state.get('fix_paused'):
                    return "I'm paused until I can see the robot again."
                destination = 'the start' if goal['target'] == 'home' else "the " + goal['target']
                if state.get('replan_at') is not None and state['time'] - state['replan_at'] < 6:
                    return f"I'm navigating around an obstacle to reach {destination}."
                return f"I'm heading to {destination}."
            return goal.get('message') or f"I'm looking for the {goal['target']}."
        if self.target:
            return f"I'm on my way to the {self.target}."
        return "I'm not going anywhere. Say: Eve, go to the bottle."

    # updates while driving ---------------------------------------------------------------------

    def battery_warning(self, page, now):
        """Say once (and every BATTERY_REPEAT s after) that WALL-E's battery is low."""
        battery = page.get('battery') or {}
        volts = battery.get('volts')
        if not isinstance(volts, (int, float)):
            return None
        if volts >= BATTERY_OK:
            self.battery_warned_at = None
            return None
        if volts >= BATTERY_LOW:
            return None
        if self.battery_warned_at is not None and now - self.battery_warned_at < BATTERY_REPEAT:
            return None
        self.battery_warned_at = now
        return (f"WALL-E's battery is low, {volts:.1f} volts. "
                f"Please charge him, {charge_time(volts)} until it's full.")

    def battery(self):
        volts = (self._state().get('battery') or {}).get('volts')
        if not isinstance(volts, (int, float)):
            return "I don't know WALL-E's battery right now."
        reply = f"WALL-E's battery is at {volts:.1f} volts, about {round(battery_left(volts) * 100)} percent."
        if volts < BATTERY_LOW:
            reply += f' Please charge him, {charge_time(volts)} until it\'s full.'
        return reply

    def tick(self, now=None):
        """A spoken update if the goal's state changed since the last tick, else None."""
        now = self.clock() if now is None else now
        page = self.remember(now)
        warning = self.battery_warning(page, now)
        if warning:
            return warning
        goal = page.get('goal_status') or {}
        if self.target and goal and goal.get('target') != self.target and now - self.sent_at > 2.:
            self.target = None  # The page stopped the drive or chose a different target.
        if self.target is None or goal.get('target') != self.target:
            return None
        if goal == self.previous_goal and now - self.sent_at < 1.5:
            return None  # The previous request, still cached on the page.
        self.previous_goal = None
        state = goal.get('state')
        first = state != self.last_state
        self.last_state = state
        if state == 'failed':
            self.target = None
            return goal['message']
        if state == 'arrived' or (state == 'found' and goal.get('message', '').startswith('Already next')):
            label, self.target = self.target, None
            self.express('celebrate')
            return "I'm back at the start." if label == 'home' else f"I've reached the {label}."
        if state == 'searching':
            if not self.warned and now - self.sent_at > NOT_SEEN_AFTER:
                self.warned = True
                return f"I still can't see the {self.target}. Say stop to cancel."
            return None
        if state != 'found':
            return None
        paused = bool(page.get('fix_paused'))
        if paused:
            self.replan = page.get('replan_at')
            if not self.paused:
                self.paused = True
                return "I've lost sight of the robot. Pausing navigation."
            return None
        self.paused = False
        if first and self.target != 'home':
            return f"I've spotted the {self.target}."
        event = page.get('replan_at')
        if event is not None and event != self.replan:
            self.replan = event
            if (0 <= page['time'] - event <= 3 and
                    (self.last_warning is None or now - self.last_warning >= 6)):
                self.last_warning = now
                return "There's an obstacle in my way. Recalculating my route."
        remaining = page.get('remaining_m')
        if remaining is not None and 0.04 < remaining <= 0.30 and not self.near:
            self.near = True
            return 'Almost there!'
