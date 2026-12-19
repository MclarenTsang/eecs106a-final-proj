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
    bot.handle('Reachy, go to the cup')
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
