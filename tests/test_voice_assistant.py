"""What the voice assistant does and answers (tools/reachy_voice/assistant.py), against a fake
field map page, and the command line in --text mode."""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from reachy_voice.assistant import NOT_SEEN_AFTER, Assistant
from reachy_voice.dashboard import Dashboard, DashboardError


class Page:
    """Stands in for Dashboard: a state dict, and the labels sent to /drive."""

    def __init__(self, objects=(), robot=(0.0, 0.0)):
        self.data = {'objects': [{'label': l, 'x': x, 'y': y} for l, x, y in objects],
                     'robot': None if robot is None else {'x': robot[0], 'y': robot[1], 'yaw': 0.0},
                     'goal_status': None}
        self.driven = []

    def state(self):
        return self.data

    def drive(self, label):
        self.driven.append(label)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


OBJECTS = [('bottle', 1.0, 0.0), ('cup', 0.0, 2.0), ('cup', 3.0, 4.0), ('apple', 1.2, 1.5)]


def test_lists_what_is_on_the_map():
    bot = Assistant(Page(OBJECTS))
    assert bot.handle('Eve, what do you see?') == 'I see two cups, an apple and a bottle.'
    assert bot.handle('what do you see?') == 'I see two cups, an apple and a bottle.'
    assert Assistant(Page(OBJECTS)).handle('what do you see?') is None
    assert Assistant(Page()).handle('Eve, list the objects') == "I don't see any objects right now."


def test_go_drives_to_the_matching_label_and_reports_progress():
    page, clock = Page(OBJECTS), Clock()
    bot = Assistant(page, clock=clock)
    assert bot.handle('Eve, go to the water bottle') == 'Going to the bottle.'
    assert page.driven == ['bottle']
    assert bot.tick() is None                                        # no status yet
    page.data['goal_status'] = {'target': 'bottle', 'state': 'searching', 'message': 'Looking'}
    assert bot.tick() is None
    page.data['goal_status'] = {'target': 'bottle', 'state': 'found', 'message': 'Found bottle'}
    assert bot.tick() == "I've spotted the bottle."                               # short: mics are off meanwhile
    assert bot.tick() is None                                        # said once
    page.data['goal_status'] = {'target': 'bottle', 'state': 'arrived',
                                'message': 'Success! The robot made it to the bottle, 3 cm from it.'}
    assert bot.tick() == "I've reached the bottle."
    assert bot.target is None and bot.tick() is None


def test_go_to_something_not_in_view_keeps_looking_and_says_so_once():
    page, clock = Page(OBJECTS), Clock()
    bot = Assistant(page, clock=clock)
    assert "don't see an umbrella" in bot.handle('Eve, find the umbrella')
    assert page.driven == ['umbrella']
    page.data['goal_status'] = {'target': 'umbrella', 'state': 'searching', 'message': '...'}
    bot.tick()
    clock.t = NOT_SEEN_AFTER + 1
    assert "still can't see the umbrella" in bot.tick()
    assert bot.tick() is None


def test_unknown_things_are_not_sent():
    page = Page(OBJECTS)
    assert "don't know what a spaceship is" in Assistant(page).handle('Eve go to the spaceship')
    assert page.driven == []


def test_stop_needs_no_wake_word_and_cancels():
    page = Page(OBJECTS)
    bot = Assistant(page)
    bot.handle('Eve, go to the bottle')
    assert bot.handle('stop') == 'Stopping. I will not go to the bottle.'
    assert page.driven == ['bottle', '']


def test_where_gives_the_distance_to_the_nearest():
    bot = Assistant(Page(OBJECTS, robot=(0.0, 0.0)))
    assert bot.handle('Eve, where is the bottle') == 'The bottle is 1.0 metres from the robot.'
    assert 'There are 2 of them' in bot.handle('Eve, where are the cups')
    assert "don't see a laptop" in bot.handle('Eve, where is the laptop')
    no_robot = Assistant(Page(OBJECTS, robot=None))
    assert no_robot.handle('Eve where is the apple') == 'The apple is at x 1.2, y 1.5 metres.'


def test_status_and_help():
    page = Page(OBJECTS)
    bot = Assistant(page)
    assert "not going anywhere" in bot.handle('Eve, status')
    page.data['goal_status'] = {'target': 'cup', 'state': 'searching', 'message': 'Looking for cup.'}
    assert bot.handle('Eve, how is it going') == 'Looking for cup.'
    assert 'You can say' in bot.handle('Eve, help')
    assert bot.handle('Eve, do a dance') == "Sorry, I didn't catch that. Do you want to hear what I can do?"
    assert 'You can say' in bot.handle('Eve, give me all the commands')


def test_a_misheard_command_offers_help_and_yes_reads_it():
    clock = Clock()
    bot = Assistant(Page(OBJECTS), clock=clock)
    assert 'Do you want to hear' in bot.handle('Eve, do a dance')
    assert 'You can say' in bot.handle('Yes.')                       # no wake word needed now
    assert bot.handle('Yes.') is None                                # but only once
    bot.handle('Eve, blah')
    assert bot.handle('No thanks') == 'Okay.'
    bot.handle('Eve, blah')
    clock.t = 20.0
    assert bot.handle('yes') is None                                 # too late: ignored


class Broken:
    def state(self):
        raise DashboardError('no page')

    def drive(self, label):
        raise DashboardError('no page')


def test_a_missing_page_is_said_not_raised():
    assert "can't reach the field map" in Assistant(Broken()).handle('Eve, what do you see')
    assert Assistant(Broken()).tick() is None


def test_driving_off_is_said_short_and_printed_in_full():
    class Off(Page):
        def drive(self, label):
            raise DashboardError('driving is off on the field map: launch with field_map_drive:=true')
    lines = []
    bot = Assistant(Off(OBJECTS), log=lines.append)
    assert bot.handle('Eve, go to the bottle') == 'Driving is turned off on the field map.'
    assert 'field_map_drive:=true' in lines[0]


def test_the_wake_word_alone_waits_for_the_command():
    page, clock = Page(OBJECTS), Clock()
    bot = Assistant(page, clock=clock, log=lambda *a: None)
    assert bot.handle('Eve.') == 'Yes?'                           # short, so she won't talk over you
    clock.t = 2.0
    assert bot.handle('go to the bottle') == 'Going to the bottle.'
    assert bot.handle('go to the cup') is None                       # woken for one sentence only
    bot.handle('Eve')
    clock.t = 20.0
    assert bot.handle('go to the cup') is None                       # too late
    assert page.driven == ['bottle']


@pytest.fixture
def fake_page():
    """A tiny HTTP server with the field map's /state.json and /drive."""
    driven = []
    state = {'objects': [{'label': 'cup', 'x': 1.0, 'y': 1.0}], 'robot': None, 'goal_status': None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps(state).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            driven.append(json.loads(self.rfile.read(int(self.headers['Content-Length'])))['label'])
            self.send_response(200)
            self.send_header('Content-Length', '12')
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}', driven
    server.shutdown()


def test_dashboard_client_and_text_mode(fake_page, monkeypatch, capsys):
    url, driven = fake_page
    page = Dashboard(url)
    assert page.state()['objects'][0]['label'] == 'cup'
    page.drive('cup')
    assert driven == ['cup']

    import voice_command
    monkeypatch.setattr('sys.stdin', io.StringIO('Eve, what do you see?\nEve, go to the mug\n\n'))
    assert voice_command.main(['--text', '--no-reachy', '--dashboard', url]) == 0
    out = capsys.readouterr().out
    assert 'EVE: I see a cup.' in out and 'EVE: Going to the cup.' in out
    assert driven == ['cup', 'cup']


def test_dashboard_errors_are_explained():
    with pytest.raises(DashboardError, match='cannot reach'):
        Dashboard('http://127.0.0.1:9', timeout=0.5).state()


def test_lists_use_the_last_few_seconds_not_one_run():
    """A laptop missing from one YOLO run is still listed; one seen once in five runs is not."""
    page, clock = Page(), Clock()
    bot = Assistant(page, clock=clock)
    runs = [[('bottle', 0.8), ('laptop', 0.6)], [('bottle', 0.7)], [('bottle', 0.75), ('laptop', 0.55)],
            [('bottle', 0.7), ('laptop', 0.5), ('chair', 0.46)], [('bottle', 0.66)]]
    for t, run in enumerate(runs):
        clock.t = float(t)
        page.data = {'time': clock.t, 'objects_age': 0.0, 'goal_status': None,
                     'objects': [{'label': l, 'confidence': c, 'x': 0, 'y': 0} for l, c in run]}
        bot.tick()
    assert bot.handle('Reachy, list all') == 'Most sure first: a bottle, 80 percent; a laptop, 60 percent.'
    assert bot.handle('Reachy, what do you see?') == 'I see a bottle and a laptop.'


class Volume:
    def __init__(self, level=60):
        self.level = level

    def get(self):
        return self.level

    def set(self, level):
        self.level = max(0, min(100, int(level)))
        return self.level


def test_louder_quieter_and_a_level():
    vol, told = Volume(60), []
    bot = Assistant(Page(OBJECTS), volume=vol, on_volume=told.append)
    assert bot.handle('Reachy, louder') == 'Volume 75.'
    assert bot.handle('Reachy, quieter') == 'Volume 60.'
    assert bot.handle('Reachy, volume 95') == 'Volume 95.'
    assert bot.handle('Reachy, louder') == 'Volume 100.'
    assert bot.handle('Reachy, louder') == 'My volume is already at the top.'
    assert bot.handle("Reachy, what's your volume") == 'My volume is 100.'
    assert told == [75, 60, 95, 100, 100]
    assert Assistant(Page()).handle('Reachy, louder') == "I can't change my volume from here."


class SelectionPage(Page):
    def navigate(self, label, near=None):
        self.driven.append((label, near))


def test_demo_phrases_and_nearest_instance():
    page = SelectionPage([('bottle', 3., 0.), ('bottle', .8, .3), ('bottle', 1.8, .3),
                          ('cup', .5, 0.)])
    bot = Assistant(page)
    assert bot.handle('Eve, introduce yourself.') == "Hi! I'm Eve, your robotic navigation assistant."
    assert bot.handle('Eve, how many bottles do you see?') == 'I see three bottles.'
    assert bot.handle('Eve, how many mugs do you see?') == 'I see a cup.'
    assert bot.handle('Eve, what’s closest to you?') == 'The cup is closest, 0.5 metres from the robot.'
    assert bot.handle('Eve, thank you.') == "You're welcome!"
    assert not page.driven
    assert bot.handle('Eve, go to the closest bottle.') == 'Going to the closest bottle.'
    assert page.driven == [('bottle', (.8, .3))]
    page.data.update(goal_status=dict(target='bottle', state='found'), time=14., replan_at=12.)
    assert 'around an obstacle' in bot.handle('Eve, what are you doing?')
    assert bot.handle('Eve, never mind.').startswith('Stopping.')
    assert page.driven[-1] == ''


def test_home_requires_map_home_and_fresh_pose():
    page = SelectionPage(OBJECTS)
    bot = Assistant(page)
    assert 'starting point' in bot.handle('Eve, come back.')
    page.data.update(home=[1., 2.], pose_age=4.)
    assert 'starting point' in bot.handle('Eve, come back.')
    assert not page.driven
    page.data.update(pose_age=.1)
    assert 'back to the start' in bot.handle('Eve, come back.')
    assert page.driven == [('home', None)]
    bot.handle('Eve, bad command')
    bot.handle('never mind')
    assert page.driven[-1] == ''


def test_expressions_and_suggestions():
    page = SelectionPage([('cup', 1., 1.), ('bottle', 1., 0.)])
    moves = []
    bot = Assistant(page, gesture=lambda *args: moves.append(args))
    bot.handle('Eve, thank you.')
    bot.handle('Eve, do a dance.')
    assert 'a cup and a bottle' in bot.handle("Eve, where's the banana?")
    page.data.update(camera=dict(x=0., y=0., yaw=0., age=.1))
    bot.handle('Eve, go to the cup')
    page.data.update(goal_status=dict(target='cup', state='arrived'))
    bot.tick()
    bot.tick()
    assert [m[0] for m in moves] == ['nod', 'shake', 'look', 'celebrate']
    assert moves[2][1] == pytest.approx(.785398, abs=.001)


def test_no_fallback_if_closest_is_unavailable():
    page = SelectionPage(OBJECTS, robot=None)
    bot = Assistant(page)
    bot.handle('Eve, go to the closest cup')
    bot.handle('Eve, go to the nearest banana')
    assert not page.driven


def test_reference_rechecks_the_original_object_only():
    page, clock = SelectionPage(OBJECTS), Clock()
    bot = Assistant(page, clock=clock)
    assert '1.0 metres' in bot.handle("Eve, where’s the bottle?")
    clock.t += 3
    assert '1.0 metres' in bot.handle("How far away is it?")
    assert bot.handle('Go to it.') == 'Going to the selected bottle.'
    assert page.driven == [('bottle', (1., 0.))]
    bot.handle('stop')
    assert bot.handle('Go to it.') is None
    assert page.driven[-1] == ''


def test_pronoun_cannot_follow_a_lost_or_replaced_object():
    page = SelectionPage(OBJECTS)
    bot = Assistant(page)
    bot.handle("Eve, where's the bottle?")
    page.data['objects'][0]['x'] += .7
    assert 'identify' in bot.handle('Go to it')
    assert not page.driven


@pytest.mark.parametrize('words,x', [('left', 0.), ('the right one', 3.), ('one on the left', 0.)])
def test_disambiguation_waits_for_an_answer(words, x):
    page = SelectionPage(OBJECTS)
    bot = Assistant(page)
    assert 'left or right' in bot.handle('Eve, go to the cup')
    assert not page.driven
    bot.handle(words)
    assert len(page.driven) == 1 and page.driven[0][1][0] == x


def test_camera_left_is_positive_lateral_and_question_does_not_move():
    page = SelectionPage([('bottle', 1., -.2), ('bottle', 1., .2)])
    page.data.update(camera=dict(x=0., y=0., yaw=0., age=.1))
    bot = Assistant(page)
    assert 'left or right' in bot.handle("Eve, where's the bottle?")
    assert 'metres' in bot.handle('left')
    assert not page.driven
    bot.handle('go to it')
    assert page.driven == [('bottle', (1., .2))]


def test_timeout_reset_and_new_destinations_require_a_new_wake_word():
    page, clock = SelectionPage(OBJECTS), Clock()
    page.data['time'] = 40.
    bot = Assistant(page, clock=clock)
    bot.handle('Eve, where is the bottle?')
    assert bot.handle('go to the apple') is None
    assert bot.handle("someone said go to it") is None
    assert bot.handle('come back') is None
    page.data['time'] = 0.
    assert 'identify' in bot.handle('go to it')
    bot.handle('Eve, go to the cup')
    clock.t += 14
    assert bot.handle('left') is None
    assert bot.handle('go to it') is None
    assert bot.handle('how many bottles do you see') is None
    assert not page.driven


def test_cancel_clears_pending_choice_and_does_not_take_a_late_side():
    page = SelectionPage(OBJECTS)
    bot = Assistant(page)
    bot.handle('Eve, go to the cup')
    bot.handle('never mind')
    assert bot.handle('right') is None and page.driven == ['']


def test_blind_test_fixes_yes_direction_and_say_that_again():
    """docs/demos.md, the blind test: she answers her name, says which side, and repeats."""
    page = Page([('chair', 1.0, 1.0), ('cup', 1.0, -1.0), ('bottle', 2.0, 0.05)], robot=(0.0, 0.0))
    page.data['camera'] = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'age': 0.1}    # looking along +x
    bot = Assistant(page)
    assert bot.handle('Eve') == 'Yes?'
    assert bot.handle('where is the chair') .startswith('The chair is on my left, 1.4 metres')
    assert bot.handle('Eve, which way is the cup').startswith('The cup is on my right,')
    assert bot.handle('Hello Eve, where is the bottle').startswith('The bottle is in front of me,')
    said = bot.handle('Eve, where is the bottle')
    assert bot.handle('Eve, say that again') == said
    assert bot.handle('Reachy, what did you say?') == said
    page.data['camera']['age'] = 9.0                                   # stale: no side
    assert bot.handle('Eve, where is the chair') == 'The chair is 1.4 metres from the robot.'


def test_low_battery_is_said_once_then_every_ten_minutes():
    page, clock = Page(OBJECTS), Clock()
    bot = Assistant(page, clock=clock)
    page.data['battery'] = {'volts': 11.6, 'age': 0.5}
    assert bot.tick(0.0) is None                                      # fine: nothing said
    page.data['battery'] = {'volts': 11.17, 'age': 0.5}               # today's reading
    said = bot.tick(1.0)
    assert said.startswith("WALL-E's battery is low, 11.2 volts. Please charge him, about 2 hours")
    assert bot.tick(2.0) is None and bot.tick(500.0) is None          # not again straight away
    assert 'battery is low' in bot.tick(602.0)                        # a reminder after 10 min
    page.data['battery'] = {'volts': 12.3, 'age': 0.5}                # charged
    assert bot.tick(603.0) is None
    page.data['battery'] = {'volts': 11.1, 'age': 0.5}
    assert 'battery is low' in bot.tick(604.0)                        # low again: said at once


def test_asking_about_the_battery():
    page = Page(OBJECTS)
    bot = Assistant(page)
    assert bot.handle("Eve, how's WALL-E's battery?") == "I don't know WALL-E's battery right now."
    page.data['battery'] = {'volts': 12.2, 'age': 0.5}
    assert bot.handle('Eve, battery level') == "WALL-E's battery is at 12.2 volts, about 86 percent."
    page.data['battery'] = {'volts': 11.1, 'age': 0.5}
    assert 'Please charge him' in bot.handle('Reachy, is WALL-E charged?')
