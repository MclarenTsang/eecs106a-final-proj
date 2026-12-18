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
