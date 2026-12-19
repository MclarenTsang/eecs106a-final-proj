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
import math
import time

from reachy_voice import commands
from reachy_voice.dashboard import DashboardError

NOT_SEEN_AFTER = 20.0    # s searching before saying it still can't see the object
WAKE_WINDOW = 6.0        # s after a lone wake word that the next sentence needs none


def spoken_error(err):
    """A short line to say for a field map error; the full one is printed."""
    text = str(err)
    if text.startswith('driving is off'):
        return 'Driving is turned off on the field map.'
    return "I can't reach the field map."


class Assistant:

    def __init__(self, page, require_wake=True, clock=time.monotonic, log=print):
        self.page = page
        self.log = log
        self.woken_until = None
        self.require_wake = require_wake
        self.clock = clock
        self.target = None              # label being driven to
        self.sent_at = None
        self.last_state = None
        self.warned = False

    # one sentence ------------------------------------------------------------------------------

    def _state(self):
        return self.page.state() or {}

    @staticmethod
    def _labels(state):
        return [str(o.get('label', '')).lower() for o in state.get('objects') or [] if o.get('label')]

    def handle(self, text):
        """The reply to one transcribed sentence, or None when it wasn't meant for us."""
        now = self.clock()
        woken = self.woken_until is not None and now <= self.woken_until
        self.woken_until = None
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
                return commands.list_reply(self._labels(self._state()))
            if cmd.kind == 'status':
                return self.status()
            if cmd.kind == 'where':
                return self.where(cmd.target)
            if cmd.kind == 'go':
                return self.go(cmd.target)
        except DashboardError as err:
            self.log(f'field map: {err}')
            return spoken_error(err)
        return "Sorry, I didn't get that. " + commands.HELP_REPLY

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
        if self.target is None:
            return None
        now = self.clock() if now is None else now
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
