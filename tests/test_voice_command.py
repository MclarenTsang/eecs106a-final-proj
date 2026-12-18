"""The voice tool's loops (tools/voice_command.py): speaking doesn't stop the listening, a new
reply cuts off the old one, and the keyboard stop. Fake Reachy, fake speech, no network."""
import threading
import time

import numpy as np
import pytest
import voice_command
from reachy_voice import speech


class Reachy:
    """Stands in for speech.ReachyAudio: say() blocks for `length` s unless hushed."""

    def __init__(self, length=1.0):
        self.length = length
        self.said, self.hushes = [], 0
        self.hushed = threading.Event()
        self.reads = 0

    def say(self, pcm, rate, wait=True):
        self.said.append(pcm)
        self.hushed.clear()
        self.hushed.wait(self.length)
        return True

    def hush(self):
        self.hushes += 1
        self.hushed.set()

    def read(self, timeout=0.1):
        self.reads += 1
        time.sleep(0.01)
        if self.reads > 60:
            return None, False                   # the link closes: listen_loop returns
        return np.zeros(160, dtype=np.float32), False


class Bot:
    def __init__(self):
        self.stops = 0

    def stop(self):
        self.stops += 1
        return 'Stopping.'

    def tick(self):
        return None

    def handle(self, text):
        return None


@pytest.fixture
def tts(monkeypatch):
    monkeypatch.setattr(speech, 'synthesize', lambda text: (text.encode(), 16000))


def wait_for(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.01)
    return cond()


def test_the_mic_keeps_being_read_while_reachy_talks(tts):
    reachy = Reachy(length=5.0)
    say = voice_command.Voice(reachy, log=lambda *a: None)
    say('Hello. I am listening.')
    assert wait_for(lambda: reachy.said)
    t0 = time.monotonic()
    assert voice_command.listen_loop(reachy, lambda a: '', Bot(), say, log=lambda *a: None) == 1
    assert reachy.reads > 60 and time.monotonic() - t0 < 2.0       # not held up by the 5 s reply
    say.close()


def test_a_reply_cuts_off_what_is_being_said(tts):
    reachy = Reachy(length=5.0)
    say = voice_command.Voice(reachy, log=lambda *a: None)
    say('A long update.')
    assert wait_for(lambda: reachy.said)
    say('Stopping.', interrupt=True)
    assert wait_for(lambda: len(reachy.said) == 2)
    assert reachy.hushes == 1 and reachy.said[1] == b'Stopping.'
    say.close()


def test_updates_wait_their_turn(tts):
    reachy = Reachy(length=0.1)
    say = voice_command.Voice(reachy, log=lambda *a: None)
    say('One.')
    say('Two.')
    assert wait_for(lambda: len(reachy.said) == 2)
    assert reachy.hushes == 0 and reachy.said == [b'One.', b'Two.']
    say.close()


def test_a_failing_voice_program_is_reported(monkeypatch):
    def broken(text):
        raise speech.SpeechError('say wrote audio this tool cannot read')
    monkeypatch.setattr(speech, 'synthesize', broken)
    lines = []
    say = voice_command.Voice(Reachy(), log=lines.append)
    say('Hello.')
    assert wait_for(lambda: any('text-to-speech failed' in l for l in lines))
    say.close()


def test_enter_stops_the_robot_at_once(tts):
    reachy, bot = Reachy(length=5.0), Bot()
    say = voice_command.Voice(reachy, log=lambda *a: None)
    say('On my way.')
    assert wait_for(lambda: reachy.said)
    t0 = time.monotonic()
    voice_command.keyboard_stop(bot, say, lines=['\n', 's\n', 'hello\n'], log=lambda *a: None)
    assert bot.stops == 2 and time.monotonic() - t0 < 0.5
    assert reachy.hushes >= 1
    say.close()


def test_keyboard_stop_sends_an_empty_drive():
    from reachy_voice.assistant import Assistant

    class Page:
        driven = []

        def state(self):
            return {'objects': [{'label': 'cup', 'x': 1.0, 'y': 0.0}]}

        def drive(self, label):
            self.driven.append(label)

    page = Page()
    bot = Assistant(page)
    bot.handle('Eve, go to the cup')
    voice_command.keyboard_stop(bot, voice_command.Voice(None, log=lambda *a: None),
                                lines=['\n'], log=lambda *a: None)
    assert page.driven == ['cup', ''] and bot.target is None


def test_mac_voice_writes_wave_files(monkeypatch):
    monkeypatch.setattr(speech.platform, 'system', lambda: 'Darwin')
    cmd = speech._tts_command('hi', 'x.wav')
    assert '--file-format=WAVE' in cmd and '--data-format=LEI16@16000' in cmd


def test_unreadable_voice_output_raises_with_the_reason(monkeypatch, tmp_path):
    def fake_cmd(text, path):
        with open(path, 'wb') as f:
            f.write(b'FORM....AIFF')                 # not a WAV file
        return ['say', '-o', path, text]
    monkeypatch.setattr(speech, '_tts_command', fake_cmd)
    monkeypatch.setattr(speech.subprocess, 'run', lambda *a, **k: None)
    with pytest.raises(speech.SpeechError, match='cannot read'):
        speech.synthesize('hi')


class Speaker(Reachy):
    """Reachy whose mics hear `audio` (then the link closes)."""

    def __init__(self, audio):
        super().__init__(length=0.0)
        self.chunks = [audio[i:i + 1600] for i in range(0, len(audio), 1600)]

    def read(self, timeout=0.1):
        return (self.chunks.pop(0), False) if self.chunks else (None, False)


def sentence_audio(*parts):
    """Alternating quiet and 'speech' seconds, starting quiet: a fake microphone stream."""
    rate, out = 16000, []
    for i, seconds in enumerate(parts):
        t = np.arange(int(seconds * rate)) / rate
        out.append(0.1 * np.sin(2 * np.pi * 180 * t).astype(np.float32) if i % 2 else
                   np.random.default_rng(i).standard_normal(len(t)).astype(np.float32) * 0.002)
    return np.concatenate(out)


class Heard(Bot):
    def __init__(self):
        super().__init__()
        self.handled = []

    def handle(self, text):
        self.handled.append(text)
        return 'Stopping.' if 'stop' in text.lower() else None


def test_a_spoken_stop_is_acted_on_early_and_only_once():
    bot, heard = Heard(), []

    def stt(audio):
        heard.append(len(audio) / 16000)
        return 'Stop.' if len(audio) < 0.8 * 16000 else 'Reachy, what do you see?'

    reachy = Speaker(sentence_audio(1.0, 0.4, 1.5))
    say = voice_command.Voice(None, log=lambda *a: None)
    voice_command.listen_loop(reachy, stt, bot, say, log=lambda *a: None)
    assert bot.handled == ['Stop.'] and len(heard) == 1             # the early clip only


def test_a_pause_after_the_name_still_gives_the_whole_command():
    bot = Heard()
    stt = lambda audio: 'Reachy.' if len(audio) < 0.8 * 16000 else 'Reachy, what do you see?'
    reachy = Speaker(sentence_audio(1.0, 0.5, 0.5, 1.2, 1.5))
    voice_command.listen_loop(reachy, stt, bot, voice_command.Voice(None, log=lambda *a: None),
                              log=lambda *a: None)
    assert bot.handled == ['Reachy, what do you see?']


@pytest.mark.parametrize('heard, saying, stop', [
    ('Stop!', 'Going to the bottle.', True),
    ('Eve, give up.', 'I see two bottles and a chair.', True),
    ('Stop.', 'Stopping. I will not go to the bottle.', False),      # her own word
    ('or just stop', 'You can say: what do you see? Or just: stop.', False),
    ('Cancel!', 'You can say: what do you see? Or just: stop.', True),
    ('what do you see', 'Going to the bottle.', False),
    ('', 'Going to the bottle.', False),
])
def test_a_stop_heard_while_talking_must_not_be_her_own_word(heard, saying, stop):
    assert voice_command.barge_stop(heard, saying) is stop


class Talking(Speaker):
    """Eve is talking the whole time (speaking=True)."""

    def read(self, timeout=0.1):
        return (self.chunks.pop(0), True) if self.chunks else (None, True)


class Hushable:
    def __init__(self, saying):
        self.current, self.hushes, self.said = saying, 0, []

    def hush(self):
        self.hushes += 1

    def __call__(self, text, interrupt=False):
        self.said.append(text)


def test_a_spoken_stop_cuts_her_off_while_she_talks():
    bot, say = Heard(), Hushable('I see two bottles, a chair, a cup and a laptop.')
    reachy = Talking(sentence_audio(0.2, 2.0))
    voice_command.listen_loop(reachy, lambda audio: 'Stop!', bot, say, log=lambda *a: None)
    assert bot.handled and bot.handled[0] == 'Stop!' and say.hushes >= 1
    assert 'Stopping.' in say.said


def test_her_own_stop_does_not_stop_her_and_barge_in_can_be_off():
    bot, say = Heard(), Hushable('Stopping. I will not go to the bottle.')
    voice_command.listen_loop(Talking(sentence_audio(0.2, 2.0)), lambda audio: 'Stopping.', bot, say,
                              log=lambda *a: None)
    assert bot.handled == [] and say.hushes == 0
    say = Hushable('Going to the bottle.')
    voice_command.listen_loop(Talking(sentence_audio(0.2, 2.0)), lambda audio: 'Stop!', bot, say,
                              log=lambda *a: None, barge=False)
    assert bot.handled == []


class Silent:
    """A link that stays open but sends nothing: a stall."""

    def read(self, timeout=0.1):
        return np.zeros(0, dtype=np.float32), False


def test_no_audio_for_a_while_counts_as_a_stalled_link():
    t = [0.0]

    def clock():
        t[0] += 0.5
        return t[0]

    code = voice_command.listen_loop(Silent(), lambda a: '', Bot(), lambda *a, **k: None,
                                     log=lambda *a: None, clock=clock, stall=5.0)
    assert code == 2 and 5.0 < t[0] < 8.0


def test_reconnect_keeps_trying_and_says_so_on_the_page():
    from reachy_voice.transcript import Transcript
    log, tries, slept = Transcript(), [], []

    def connect():
        tries.append(log.snapshot()['status'])
        if len(tries) < 3:
            raise ConnectionRefusedError('refused')
        return 'link'

    link = voice_command.reconnect(connect, log, log=lambda *a, **k: None, sleep=slept.append)
    assert link == 'link' and tries == ['reconnecting'] * 3 and len(slept) == 2
    assert log.snapshot()['status'] == 'reconnecting'             # until her audio really comes


def test_back_is_called_once_when_audio_really_arrives():
    calls = []
    voice_command.listen_loop(Reachy(), lambda a: '', Bot(), lambda *a, **k: None,
                              log=lambda *a: None, back=lambda: calls.append(1))
    assert calls == [1]


class Dropping(Reachy):
    """The first sentence fails like a dropped link; later ones play."""

    def __init__(self):
        super().__init__(length=0.0)
        self.failed = False

    def say(self, pcm, rate, wait=True):
        if not self.failed:
            self.failed = True
            raise BrokenPipeError('link dropped')
        return super().say(pcm, rate, wait)


def test_eve_keeps_talking_after_the_link_drops_and_comes_back(tts):
    reachy = Dropping()
    say = voice_command.Voice(reachy, log=lambda *a: None)
    say('This one is lost.')
    assert wait_for(lambda: reachy.failed and say.idle())
    say.reachy = None                                   # down: printed only, nothing queued
    say('Shown in the transcript only.')
    say.reachy = reachy                                 # back
    say("I'm back.")
    assert wait_for(lambda: reachy.said == [b"I'm back."])
