"""Voice commands: sentences to commands, spoken names to YOLO labels (tools/reachy_voice)."""
import pytest
from reachy_voice import commands
from reachy_voice.commands import Command, list_reply, match_label, parse


@pytest.mark.parametrize('text, kind, target', [
    ('Eve, go to the bottle.', 'go', 'bottle'),
    ('Hey Eve, can you drive over to the red water bottle please', 'go', 'red water bottle'),
    ('Eve, find the umbrella', 'go', 'umbrella'),
    ('Eve take me to a cup', 'go', 'cup'),
    ('Eve, what do you see?', 'list', ''),
    ('Eve, what objects are there', 'list', ''),
    ('Eve list all the objects', 'list', ''),
    ('Eve, where is the laptop?', 'where', 'laptop'),
    ("Eve, are we there yet", 'status', ''),
    ('Eve, help', 'help', ''),
    ('Eve', 'help', ''),
    ('Eve, sing a song', 'unknown', ''),
])
def test_sentences_with_the_wake_word(text, kind, target):
    cmd = parse(text)
    assert (cmd.kind, cmd.target) == (kind, target)


def test_without_the_wake_word_only_stop_counts():
    assert parse('go to the bottle').kind == 'none'
    assert parse('what do you see').kind == 'none'
    assert parse('Stop!').kind == 'stop'
    assert parse('cancel that').kind == 'stop'
    assert parse('go to the bottle', require_wake=False) == Command('go', 'bottle', 'go to the bottle')


def test_stop_sign_is_an_object_not_a_stop():
    assert parse('Eve, go to the stop sign') == Command('go', 'stop sign', 'go to the stop sign')
    assert parse('Eve stop, go back').kind == 'stop'


def test_empty_and_noise():
    assert parse('').kind == 'none'
    assert parse('  ...  ').kind == 'none'


@pytest.mark.parametrize('spoken, labels, label', [
    ('bottle', ['bottle', 'cup'], 'bottle'),
    ('the bottles', ['bottle'], 'bottle'),
    ('mug', ['cup', 'bottle'], 'cup'),
    ('red water bottle', [], 'bottle'),
    ('my phone', [], 'cell phone'),
    ('cell phones', [], 'cell phone'),
    ('laptap', ['laptop'], 'laptop'),          # Whisper mishearing
    ('green apple', ['apple', 'orange'], 'apple'),
    ('umbrella', [], 'umbrella'),             # not on the map, but YOLO knows it
    ('spaceship', ['cup'], None),
    ('', ['cup'], None),
])
def test_match_label(spoken, labels, label):
    assert match_label(spoken, labels) == label


def test_match_prefers_what_is_on_the_map():
    # 'wine glass' and 'cup' are both COCO; 'glass' means cup unless only a wine glass is there
    assert match_label('glass', ['cup']) == 'cup'
    assert match_label('wine glass', ['wine glass', 'cup']) == 'wine glass'


def test_list_reply_counts_and_orders():
    assert list_reply([]) == "I don't see any objects right now."
    assert list_reply(['bottle']) == 'I see a bottle.'
    assert list_reply(['cup', 'bottle', 'cup', 'apple']) == 'I see two cups, an apple and a bottle.'
    assert list_reply(['person', 'person']) == 'I see two people.'


def test_every_coco_class_matches_itself():
    for name in commands.COCO:
        assert match_label(name) == name, name


@pytest.mark.parametrize('text', ['Eve, list all', 'Eve, list off', 'Eve list everything',
                                  'Eve, how sure are you?', 'Eve, list all by confidence'])
def test_list_all_by_confidence(text):
    assert parse(text).kind == 'list_all'


def test_what_do_you_see_and_list_all_objects_keep_the_grouped_list():
    assert parse('Eve, what do you see?').kind == 'list'
    assert parse('Eve, list all objects').kind == 'list'


def test_list_all_reply_goes_from_most_to_least_sure():
    objects = [{'label': 'couch', 'confidence': 0.74}, {'label': 'bottle', 'confidence': 0.861},
               {'label': 'apple', 'confidence': 0.5}, {'label': 'cup', 'confidence': None}]
    assert commands.list_all_reply(objects) == (
        'Most sure first: a bottle, 86 percent; a couch, 74 percent; an apple, 50 percent.')
    assert commands.list_all_reply([{'label': 'cup', 'confidence': 0.9}]) == 'I see a cup, 90 percent.'
    assert commands.list_all_reply([]) == "I don't see any objects right now."
    many = [{'label': 'cup', 'confidence': 0.9 - i / 100} for i in range(10)]
    assert commands.list_all_reply(many).endswith('And 2 more.')


@pytest.mark.parametrize('said, how', [
    ('Reachy, louder', 'up'), ('Reachy, speak up', 'up'), ('Reachy, turn it up', 'up'),
    ('Reachy, quieter', 'down'), ("Reachy, you're too loud", 'down'), ('Reachy, volume down', 'down'),
    ('Reachy, volume 50', '50'), ('Reachy, set the volume to 30', '30'), ('Reachy, full volume', '100'),
    ("Reachy, what's your volume?", 'ask'),
])
def test_volume_commands(said, how):
    cmd = commands.parse(said)
    assert (cmd.kind, cmd.target) == ('volume', how)
def test_eve_wake_word_and_spoken_help():
    assert parse('Okay EVE, go to the bottle').kind == 'go'
    assert parse('Reachy, go to the bottle').kind == 'go'      # both names work
    assert parse('Hello Eve, what do you see').kind == 'list'
    assert 'Eve, ' in commands.HELP_REPLY
    assert 'Reachy' not in commands.HELP_REPLY


@pytest.mark.parametrize('question', ['How many bottles do you see?', 'How many bottles can you see?',
                                      'How many bottles are there?', 'How many bottles?'])
def test_count_questions(question):
    cmd = parse('Eve, ' + question)
    assert (cmd.kind, cmd.target) == ('count', 'bottles')


@pytest.mark.parametrize('words', ["don't go to the bottle", 'do not drive to the cup', 'never mind'])
def test_negative_instructions_cancel_instead_of_moving(words):
    assert parse('Eve, ' + words).kind == 'stop'


@pytest.mark.parametrize('words', ['Give up', 'give up.', 'Forget it', 'forget about it', 'Quit',
                                   "That's enough"])
def test_ways_people_say_stop_need_no_name(words):
    """Heard in a live test: "Give up" didn't stop the robot."""
    assert parse(words).kind == 'stop'
