"""What to do and what to answer for each sentence. No audio and no network here.

    bot = Assistant(page)                    # page: Dashboard, or anything with state() / drive()
    bot.handle('Reachy, go to the bottle')   # -> "Going to the bottle." (and sends the goal)
    bot.tick(now)                            # -> "On my way." or None

While a goal is active, tick() turns object_goal_node's status (/eye/goal_status, on the page as
goal_status) into short spoken updates: found, arrived, lost. They are kept short because the
voice tool ignores the microphones while Reachy talks.

The wake word said on its own ("Reachy." ... "go to the bottle") wakes it for WAKE_WINDOW s, so a
pause after the name doesn't lose the command. It says nothing back then (it would talk over you).
"""
import collections
import math
import time

from reachy_voice import commands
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
    if text.startswith('driving is off'):
        return 'Driving is turned off on the field map.'
    return "I can't reach the field map."


class Assistant:

    def __init__(self, page, require_wake=True, clock=time.monotonic, log=print, volume=None,
                 on_volume=None):
        self.page = page
        self.volume = volume            # ReachyVolume, or None when Reachy's daemon isn't reachable
        self.on_volume = on_volume      # told the new level, e.g. so the page's slider follows
        self.log = log
        self.woken_until = None
        self.offered_until = None       # when the yes/no to the help offer stops counting
        self.require_wake = require_wake
        self.clock = clock
        self.target = None              # label being driven to
        self.sent_at = None
        self.last_state = None
        self.warned = False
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
            return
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

    def handle(self, text):
        """The reply to one transcribed sentence, or None when it wasn't meant for us."""
        now = self.clock()
        woken = self.woken_until is not None and now <= self.woken_until
        self.woken_until = None
        offered = self.offered_until is not None and now <= self.offered_until
        self.offered_until = None
        if offered:
            answer = commands.normalise(text)
            if commands.YES.search(answer):
                return commands.HELP_REPLY
            if commands.NO.search(answer):
                return 'Okay.'
        cmd = commands.parse(text, self.require_wake and not woken)
        try:
            if cmd.kind == 'none':
                return None
            if cmd.kind == 'help' and not cmd.text and self.require_wake:
                # Just the name: take the next sentence without it. No spoken reply, since
                # the person is probably still talking and Reachy would not hear them.
                self.woken_until = now + WAKE_WINDOW
                self.log('heard the name only: listening for the command')
                return None

            if cmd.kind == 'stop':
                return self.stop()
            if cmd.kind == 'help':
                return commands.HELP_REPLY
            if cmd.kind == 'list':
                return commands.list_reply(self._labels({'objects': self.recent_objects()}))
            if cmd.kind == 'list_all':
                return commands.list_all_reply(self.recent_objects())
            if cmd.kind == 'volume':
                return self.set_volume(cmd.target)
            if cmd.kind == 'status':
                return self.status()
            if cmd.kind == 'where':
                return self.where(cmd.target)
            if cmd.kind == 'go':
                return self.go(cmd.target)
        except DashboardError as err:
            self.log(f'field map: {err}')
            return spoken_error(err)
        # Misheard or not a command: offer the list, don't read it out every time.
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

    def go(self, spoken):
        state = self._state()
        labels = self._labels(state)
        label = commands.match_label(spoken, labels)
        if label is None:
            return (f"I don't know what {commands.article(spoken)} {spoken} is. "
                    'I can find things like a bottle, a cup or a laptop.')
        self.page.drive(label)
        self.target, self.sent_at, self.last_state, self.warned = label, self.clock(), None, False
        if label in labels:
            return f'Going to the {label}.'
        return f"I don't see {commands.article(label)} {label} right now. I'll keep looking for it."

    def stop(self):
        self.page.drive('')
        was = self.target
        self.target = None
        return f'Stopping. I will not go to the {was}.' if was else 'Stopping.'

    def where(self, spoken):
        state = self._state()
        labels = self._labels(state)
        label = commands.match_label(spoken, labels)
        if label is None or label not in labels:
            return f"I don't see {commands.article(label) + ' ' + label if label else 'that'} right now."
        objects = [o for o in state['objects'] if str(o.get('label', '')).lower() == label]
        robot = state.get('robot')
        if robot is None:
            o = objects[0]
            return f"The {label} is at x {o['x']:.1f}, y {o['y']:.1f} metres."
        nearest = min(objects, key=lambda o: math.hypot(o['x'] - robot['x'], o['y'] - robot['y']))
        gap = math.hypot(nearest['x'] - robot['x'], nearest['y'] - robot['y'])
        more = f' There are {len(objects)} of them; that is the nearest.' if len(objects) > 1 else ''
        return f'The {label} is {gap:.1f} metres from the robot.{more}'

    def status(self):
        goal = self._state().get('goal_status')
        if goal and goal.get('target'):
            return goal.get('message') or f"I'm looking for the {goal['target']}."
        if self.target:
            return f"I'm on my way to the {self.target}."
        return "I'm not going anywhere. Say: Reachy, go to the bottle."

    # updates while driving ---------------------------------------------------------------------

    def tick(self, now=None):
        """A spoken update if the goal's state changed since the last tick, else None."""
        now = self.clock() if now is None else now
        self.remember(now)
        if self.target is None:
            return None
        try:
            goal = self._state().get('goal_status')
        except DashboardError:
            return None
        if not goal or goal.get('target') != self.target:
            return None
        state = goal.get('state')
        if state == self.last_state:
            if (state == 'searching' and not self.warned and
                    now - self.sent_at > NOT_SEEN_AFTER):
                self.warned = True
                return f"I still can't see the {self.target}. Say stop to cancel."
            return None
        self.last_state = state
        if state == 'found':
            return 'On my way.'
        if state == 'arrived':
            self.target = None
            return goal.get('message') or 'I made it.'
        return None
