"""What Reachy has seen on the field, by name, so "go to the red box" needs no new search.

Two sources feed it:
  tagged boxes   perception's /eye/seen_objects. Each has its name from tags.yaml (or "box <id>")
                 and a footprint from its measured size. Positions are good to a centimetre or two.
  open vision    an object an OWLv2 search located, stored under the words it was asked for.
                 Positions are good to a few centimetres.

An entry keeps the last place the object was seen until `max_age` has passed, so a box that has
left the camera's view can still be driven to. A tagged entry wins over a vision entry with the
same name: they are most likely the same object, and the tag is the better measurement.
Pure Python, no ROS.
"""
import json
import math
import re
from dataclasses import dataclass, field

MAX_AGE = 600.0      # s an entry stays usable after the object was last seen
_ARTICLE = re.compile(r'^(?:the|a|an)\s+')


def normalise(words):
    """Lower case, single spaces, no leading article: 'The  Red Box' -> 'red box'."""
    return _ARTICLE.sub('', ' '.join(str(words).lower().split()))


@dataclass
class Seen:
    name: str
    xy: tuple                       # (x, y) in W: the box centre, or the floor contact
    stamp: float                    # s, when it was last seen
    source: str                     # 'tag' or 'vision'
    footprint: tuple = ()           # ((x, y), ...) floor outline in W, () if not known
    aliases: tuple = ()
    tag_id: int = None
    keys: frozenset = field(init=False)

    def __post_init__(self):
        self.keys = frozenset(normalise(k) for k in (self.name, *self.aliases))


class ObjectMemory:

    def __init__(self, max_age=MAX_AGE):
        self.max_age = max_age
        self.tagged = {}            # {tag id: Seen}
        self.vision = {}            # {name key: Seen}

    def update_tagged(self, objects):
        """objects: perception's /eye/seen_objects, as parsed JSON or the raw text.

        Returns the number of boxes taken. Malformed entries are skipped.
        """
        if isinstance(objects, str):
            try:
                objects = json.loads(objects)
            except ValueError:
                return 0
        taken = 0
        for o in objects if isinstance(objects, list) else ():
            try:
                tag_id = int(o['id'])
                xy = (float(o['x']), float(o['y']))
                stamp = float(o['stamp'])
                footprint = tuple((float(x), float(y)) for x, y in o.get('footprint') or ())
                name = str(o.get('name') or f'box {tag_id}')
                aliases = tuple(str(a) for a in o.get('aliases') or ())
            except (KeyError, TypeError, ValueError):
                continue
            if not all(map(math.isfinite, (*xy, stamp))):
                continue
            old = self.tagged.get(tag_id)
            if old is None or stamp >= old.stamp:
                self.tagged[tag_id] = Seen(name, xy, stamp, 'tag', footprint,
                                           aliases + (f'box {tag_id}', f'tag {tag_id}'), tag_id)
            taken += 1
        return taken

    def remember(self, name, xy, stamp, footprint=()):
        """Store what an open-vision search located, under the words it was asked for."""
        key = normalise(name)
        self.vision[key] = Seen(key, tuple(map(float, xy)), float(stamp), 'vision',
                                tuple(tuple(map(float, p)) for p in footprint))

    def lookup(self, phrase, now):
        """('found', Seen), ('ambiguous', None), ('stale', Seen) or ('unknown', None)."""
        key = normalise(phrase)
        tagged = [s for s in self.tagged.values() if key in s.keys]
        matches = tagged or [s for s in self.vision.values() if key in s.keys]
        if not matches:
            return 'unknown', None
        fresh = [s for s in matches if now - s.stamp <= self.max_age]
        if len(fresh) > 1:
            return 'ambiguous', None
        if fresh:
            return 'found', fresh[0]
        return 'stale', max(matches, key=lambda s: s.stamp)

    def names(self, now):
        """The names of everything usable now, tagged first, for "what have you seen"."""
        fresh = [s for s in (*self.tagged.values(), *self.vision.values())
                 if now - s.stamp <= self.max_age]
        names = []
        for s in fresh:
            if s.name not in names:
                names.append(s.name)
        return names
