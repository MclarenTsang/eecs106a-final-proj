import pytest

from eye_mission.command_parser import parse

TARGETS = {
    'red box': ['red box', 'red cube'],
    'box': ['box'],
    'door': ['door', 'exit'],
    'ball': ['ball', 'the green ball'],
}

# (spoken text, expected target or None)
CASES = [
    ('red box', 'red box'),
    ('red cube', 'red box'),                         # synonym
    ('Go to the red box, please.', 'red box'),       # filler and punctuation
    ('UM... FIND THE DOOR!!', 'door'),               # upper case, filler
    ('take me to the exit', 'door'),
    ('  go   to   the\tdoor  ', 'door'),             # odd whitespace
    ('a box', 'box'),
    ('find the red box please', 'red box'),          # longest synonym beats "box"
    ('is that a ball?', 'ball'),
    ('go to the green ball', 'ball'),                # synonym that contains a filler word
    ('go to the doorway', None),                     # "door" inside a longer word
    ('the boxes', None),                             # "box" inside a longer word
    ('', None),
    ('please', None),                                # filler only
    ('what is the weather today', None),             # no target
    ('go to the table', None),                       # object not in targets
    ('door or ball', None),                          # two targets
    ('go to the exit or the red cube', None),        # two targets, different lengths
    ('door door', 'door'),                           # same target twice is not ambiguous
]


@pytest.mark.parametrize('text, expected', CASES)
def test_parse(text, expected):
    assert parse(text, TARGETS) == expected


def test_shared_synonym_is_ambiguous():
    targets = {'front door': ['exit'], 'back door': ['exit']}
    assert parse('exit', targets) is None


def test_no_targets():
    assert parse('go to the door', {}) is None
