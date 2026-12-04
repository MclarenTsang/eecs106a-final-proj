"""The operator's search for an object: when to scan, where to hold, and when to lock on.

Pure logic, no sockets, no model. The preview tool feeds it operator actions and one detection
result per processed frame, and sends whatever messages it returns to the bridge's operator port
(message formats: reachy_bridge/README.md). Stamps are the bridge's clock; `now` is the
caller's monotonic clock and is only used for timeouts.

Both styles lock on the same rule: the object is isolated on two still frames in a row.
In `auto` the head is scanning and a result describes a frame 1-3 s old, so the first isolated
result sends the head back to where that frame was taken and holds it there; the still frames
taken after that decide.
"""
import math

STYLES = ('auto', 'manual')
STILL_FRAMES = 2        # isolated still frames in a row that lock on
# s after `look` without a lock before scanning resumes. The detector can take 3 s a frame:
# one frame already in hand when `look` goes out, then the two still ones.
HOLD_TIMEOUT = 12.0
NUDGE = math.radians(5)
# left turns the head left (positive pan); up looks up (negative pitch)
NUDGES = {'left': (NUDGE, 0.0), 'right': (-NUDGE, 0.0), 'up': (0.0, -NUDGE), 'down': (0.0, NUDGE)}

NO_BASE_STATION = 'no base station is connected to the bridge, so the TurtleBot will not move'


def mode(name):
    return {'type': 'mode', 'mode': name}


def nudge(direction):
    pan, pitch = NUDGES[direction]
    return {'type': 'nudge', 'pan': pan, 'pitch': pitch}


class Search:
    """States: idle, scanning, holding (auto, head parked on a candidate) and steering (manual)."""

    def __init__(self):
        self.style = 'auto'
        self.state = 'idle'
        self.phrase = None
        self.outcome = 'No search running.'
        self._since = 0.0       # ignore frames stamped at or before this
        self._last = 0.0        # stamp of the last frame that counted
        self._count = 0
        self._held_at = 0.0
        self._ambiguous = False

    @property
    def active(self):
        return self.state != 'idle'

    @property
    def message(self):
        if self.state == 'idle':
            return self.outcome
        if self.state == 'scanning':
            text = f'Scanning for {self.phrase}.'
        elif self.state == 'holding':
            text = f'Checking {self.phrase} ({self._count} of {STILL_FRAMES} still frames).'
        else:
            text = f'Steer to {self.phrase} with the arrows ({self._count} of {STILL_FRAMES} still frames).'
        return text + (' More than one match is in view.' if self._ambiguous else '')

    def _begin(self, since):
        self.state = 'steering' if self.style == 'manual' else 'scanning'
        self._count = 0
        self._ambiguous = False
        if since is not None:
            self._since = self._last = since
        return [mode('manual' if self.style == 'manual' else 'scan')]

    def start(self, phrase, since):
        """Begin looking for `phrase`. `since` is the newest frame stamp seen so far."""
        self.phrase = phrase
        return self._begin(0.0 if since is None else since)

    def stop(self):
        """Back to following. Sent even when idle: nudges leave the head in manual."""
        self.state = 'idle'
        self.outcome = 'Following. No search running.'
        return [mode('follow')]

    def set_phrase(self, phrase):
        """A new phrase makes the old search meaningless, so it ends."""
        return self.stop() if self.active and phrase != self.phrase else []

    def set_style(self, style, since=None):
        if style not in STYLES:
            raise ValueError(style)
        self.style = style
        return self._begin(since) if self.active else []

    def abort(self, reason):
        """The bridge went away. It returns to follow by itself; there is nothing to send."""
        if self.active:
            self.state = 'idle'
            self.outcome = reason

    def tick(self, now):
        if self.state == 'holding' and now - self._held_at >= HOLD_TIMEOUT:
            return self._rescan()
        return []

    def _rescan(self):
        self.state = 'scanning'
        self._count = 0
        return [mode('scan')]

    def result(self, header, status, detection, jpeg_size, phrase, now):
        """One processed frame: its header, isolate()'s answer and the JPEG's (width, height)."""
        messages = self.tick(now)
        if messages:
            return messages     # this frame was taken before the head was sent scanning again
        try:
            stamp = float(header['stamp'])
            yaw, pitch = float(header['head_yaw']), float(header['head_pitch'])
            width, height = float(header['width']), float(header['height'])
        except (KeyError, TypeError, ValueError):
            return messages
        if not self.active or phrase != self.phrase or stamp <= self._since:
            return messages
        if self.state == 'scanning':
            self._ambiguous = status == 'ambiguous'
            if status == 'isolated':
                # The head has moved on since this frame was taken: go back to where it was.
                self.state, self._count, self._held_at, self._last = 'holding', 0, now, stamp
                messages.append({'type': 'look', 'pan': yaw, 'pitch': pitch})
            return messages
        still = not header.get('moving', True) and (self.state == 'steering' or
                                                    header.get('mode') == 'manual')
        if not still or stamp <= self._last:
            return messages
        self._last = stamp
        self._ambiguous = status == 'ambiguous'
        if status != 'isolated':
            if self.state == 'holding':
                return messages + self._rescan()
            self._count = 0
            return messages
        self._count += 1
        if self._count < STILL_FRAMES:
            return messages
        jw, jh = jpeg_size
        x1, y1, x2, y2 = detection.box
        box = [round(x1 * width / jw, 1), round(y1 * height / jh, 1),
               round(x2 * width / jw, 1), round(y2 * height / jh, 1)]
        messages.append({'type': 'target', 'phrase': phrase, 'box': box,
                         'score': round(float(detection.score), 4), 'stamp': stamp})
        self.state = 'idle'
        self.outcome = (f'Sent {phrase} to the base station.' if header.get('ros') is not False else
                        f'Found {phrase}, but {NO_BASE_STATION}.')
        return messages
