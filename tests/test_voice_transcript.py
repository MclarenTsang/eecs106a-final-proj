"""The voice transcript the field map page shows (tools/reachy_voice/transcript.py)."""
import json
import urllib.request

from reachy_voice.transcript import Transcript, serve
import voice_command


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def test_lines_since_an_id_and_clear():
    log = Transcript(keep=3, clock=Clock())
    for n in range(5):
        log.add('you', f'line {n}')
    log.add('reachy', '')                                     # nothing said: not kept
    assert [l['text'] for l in log.snapshot()['lines']] == ['line 2', 'line 3', 'line 4']
    assert [l['text'] for l in log.snapshot(since=4)['lines']] == ['line 4']
    log.clear()
    assert log.snapshot()['lines'] == []


def test_starting_counts_down_then_listening():
    clock = Clock()
    log = Transcript(clock=clock)
    log.starting(5)
    clock.t += 2
    snap = log.snapshot()
    assert snap['status'] == 'starting' and snap['starts_in'] == 3
    log.listening()
    assert log.snapshot()['status'] == 'listening' and log.snapshot()['starts_in'] is None


def test_served_to_any_page_and_cleared_by_post():
    log = Transcript()
    server = serve(log, 0)
    url = f'http://127.0.0.1:{server.server_address[1]}'
    try:
        log.add('you', 'Eve, list all')
        with urllib.request.urlopen(f'{url}/transcript.json?since=0') as r:
            assert r.headers['Access-Control-Allow-Origin'] == '*'
            assert json.load(r)['lines'][0]['text'] == 'Eve, list all'
        urllib.request.urlopen(urllib.request.Request(f'{url}/clear', method='POST')).close()
        assert log.snapshot()['lines'] == []
    finally:
        server.shutdown()


def test_countdown_warns_and_then_listens():
    log, said, slept = Transcript(), [], []
    voice_command.countdown(3, log, sleep=slept.append, log=lambda text, **kw: said.append(text))
    assert 'Start your recording' in said[0] and len(slept) == 3
    assert log.snapshot()['status'] == 'listening'


def test_voice_writes_what_reachy_says_to_the_transcript():
    log = Transcript()
    voice_command.Voice(None, log=lambda *a: None, transcript=log)('Going to the bottle.')
    assert log.snapshot()['lines'][0] == {**log.snapshot()['lines'][0], 'who': 'reachy',
                                          'text': 'Going to the bottle.'}


def _post(url, body, origin=None, content_type='application/json'):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': content_type})
    if origin:
        req.add_header('Origin', origin)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as err:
        return err.code, None


def test_typed_commands_and_the_mic_switch_only_from_this_computer():
    log, ran = Transcript(), []
    server = serve(log, 0, on_command=lambda text: ran.append(text) or f'did {text}')
    url = f'http://127.0.0.1:{server.server_address[1]}'
    try:
        assert _post(f'{url}/command', {'text': 'list all'}, 'http://127.0.0.1:8771') == \
            (200, {'reply': 'did list all'})
        assert _post(f'{url}/command', {'text': 'go to the bottle'}, 'https://example.com')[0] == 403
        assert _post(f'{url}/command', {'text': 'list all'}, content_type='text/plain')[0] == 415
        assert _post(f'{url}/command', {'text': ' '})[0] == 400
        assert ran == ['list all']
        assert _post(f'{url}/mic', {'on': False}, 'http://localhost:8771') == (200, {'mic': False})
        assert log.snapshot()['mic'] is False
    finally:
        server.shutdown()


def test_a_typed_command_needs_no_wake_word_and_is_spoken():
    import threading

    class Bot:
        def handle(self, text):
            return f'heard {text}'

    said = []
    run = voice_command.typed_command(Bot(), lambda text, interrupt=False: said.append(text),
                                      threading.Lock(), log=lambda *a, **k: None)
    assert run('list all') == 'heard Eve, list all'
    assert run('Reachy, help') == 'heard Reachy, help'
    assert said == ['heard Eve, list all', 'heard Reachy, help']
def test_command_and_levels_survive_incremental_polls_and_clear():
    import numpy as np
    log = Transcript()
    log.listening()
    log.microphone(np.array([-.14, .02]), False)
    log.thinking(True)
    assert log.snapshot()['status'] == 'thinking'
    log.thinking(False, 'Eve, find the cup')
    log.add('you', 'unrelated chatter')
    snap = log.snapshot(42)
    assert snap['command'] == 'Eve, find the cup' and snap['levels'] == [.84]
    log.clear()
    assert not log.snapshot()['command']
