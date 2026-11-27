"""Spoken text to a target name. Pure Python, no ROS, no speech model."""
import re

# Words that carry no target. Phrases come before the single words they contain.
FILLER = ('take me to', 'go to', 'head to', 'please', 'find', 'um', 'uh', 'the', 'a', 'an')
_FILLER_RE = re.compile(r'\b(?:' + '|'.join(FILLER) + r')\b')


def _clean(text):
    """Lower case, punctuation to spaces, filler words dropped, spaces collapsed."""
    text = re.sub(r'[^a-z0-9]+', ' ', text.lower())
    return ' '.join(_FILLER_RE.sub(' ', text).split())


def _matches(text, targets):
    """(start, end, name) for every synonym found as whole words in the cleaned text."""
    found = []
    for name, synonyms in targets.items():
        for synonym in map(_clean, synonyms):  # same cleaning, so "the ball" still matches
            if synonym:
                for m in re.finditer(r'\b' + re.escape(synonym) + r'\b', text):
                    found.append((m.start(), m.end(), name))
    return found


def parse(text, targets):
    """Return the target named in `text`, or None if there is none or it is unclear.

    targets: {name: [synonyms]}. A match inside a longer match ("box" in "red box")
    is dropped. If two different targets are still left, return None so the caller
    asks again instead of guessing.
    """
    found = _matches(_clean(text), targets)
    kept = {name for s, e, name in found
            if not any(s2 <= s and e <= e2 and (s2, e2) != (s, e) for s2, e2, _ in found)}
    return kept.pop() if len(kept) == 1 else None
