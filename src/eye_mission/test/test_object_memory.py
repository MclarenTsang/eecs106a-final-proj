"""ObjectMemory: named objects Reachy has seen, from tags and from open vision."""
import json

import pytest

from eye_mission.object_memory import ObjectMemory, normalise

RED = {'id': 20, 'name': 'red box', 'aliases': ['crate'], 'x': 1.0, 'y': 0.5, 'yaw': 0.0,
       'w': 0.17, 'h': 0.17, 'stamp': 10.0,
       'footprint': [[0.915, 0.415], [1.085, 0.415], [1.085, 0.585], [0.915, 0.585]]}


def test_normalise_drops_case_spacing_and_articles():
    assert normalise('  The  Red   Box ') == 'red box'
    assert normalise('an apple') == 'apple'


def test_tagged_box_is_found_by_name_alias_and_id():
    memory = ObjectMemory()
    assert memory.update_tagged(json.dumps([RED])) == 1
    for phrase in ('red box', 'the red box', 'Crate', 'box 20', 'tag 20'):
        status, seen = memory.lookup(phrase, now=11.0)
        assert status == 'found' and seen.tag_id == 20, phrase
    assert seen.xy == (1.0, 0.5) and len(seen.footprint) == 4 and seen.source == 'tag'
    assert memory.lookup('blue box', now=11.0) == ('unknown', None)


def test_keeps_the_last_place_after_the_box_leaves_view_until_max_age():
    memory = ObjectMemory(max_age=60.0)
    memory.update_tagged([RED])
    memory.update_tagged([])                      # out of view: nothing new, still remembered
    assert memory.lookup('red box', now=69.0)[0] == 'found'
    status, seen = memory.lookup('red box', now=71.0)
    assert status == 'stale' and seen.tag_id == 20
    assert memory.names(71.0) == []


def test_newer_sighting_moves_the_box_and_an_older_one_does_not():
    memory = ObjectMemory()
    memory.update_tagged([RED])
    memory.update_tagged([dict(RED, x=1.5, stamp=20.0)])
    memory.update_tagged([dict(RED, x=0.2, stamp=15.0)])          # arrived late
    assert memory.lookup('red box', 21.0)[1].xy == (1.5, 0.5)


def test_two_boxes_with_one_name_are_ambiguous():
    memory = ObjectMemory()
    memory.update_tagged([RED, dict(RED, id=21, x=2.0)])
    assert memory.lookup('red box', 11.0) == ('ambiguous', None)
    assert memory.lookup('box 21', 11.0)[1].xy == (2.0, 0.5)


def test_vision_objects_are_remembered_and_tags_win_on_the_same_name():
    memory = ObjectMemory()
    memory.remember('The White Shoe', (2.2, 1.1), 30.0, footprint=[(2.1, 1.0), (2.3, 1.0), (2.3, 1.2)])
    status, seen = memory.lookup('white shoe', 31.0)
    assert status == 'found' and seen.source == 'vision' and seen.xy == (2.2, 1.1)
    memory.remember('red box', (0.0, 0.0), 30.0)
    memory.update_tagged([RED])
    assert memory.lookup('red box', 31.0)[1].source == 'tag'
    assert memory.names(31.0) == ['red box', 'white shoe']


@pytest.mark.parametrize('bad', ['not json', '{"id": 1}', [{'id': 'x'}], [{'x': 1.0}],
                                 [dict(RED, x=float('nan'))]])
def test_malformed_objects_are_skipped(bad):
    memory = ObjectMemory()
    assert memory.update_tagged(bad) == 0
    assert memory.names(0.0) == []
