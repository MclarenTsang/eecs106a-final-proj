"""Reachy's mics and speaker over the bridge's audio port (reachy_bridge/audio_link.py), and the
laptop end of it (tools/reachy_voice/speech.py), with a stand-in for mini.media. No robot."""
import socket
import threading
import time

import audio_link
import numpy as np
import protocol
import pytest
from reachy_voice import speech


class Media:
    """What audio_link uses of mini.media. Records stereo float32 like the GStreamer backend."""

    def __init__(self, rate=16000):
        self.rate = rate
        self.pushed = []
        self.calls = []
        t = np.arange(int(0.02 * rate)) / rate
        tone = 0.25 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
        self.chunk = np.column_stack([tone, tone])

    def get_input_audio_samplerate(self):
        return self.rate

    def get_output_audio_samplerate(self):
        return self.rate

    def start_recording(self):
        self.calls.append('start_recording')

    def stop_recording(self):
        self.calls.append('stop_recording')

    def get_audio_sample(self):
        time.sleep(0.02)                       # the GStreamer backend blocks up to 20 ms
        return self.chunk

    def start_playing(self):
        self.calls.append('start_playing')

    def stop_playing(self):
        self.calls.append('stop_playing')

    def push_audio_sample(self, samples):
        self.pushed.append(np.asarray(samples))


@pytest.fixture
def link():
    media = Media()
    server, client = socket.socketpair()
    stop = threading.Event()
    al = audio_link.AudioLink(media, log=lambda *a: None)
    thread = threading.Thread(target=al.serve, args=(server, stop), daemon=True)
    thread.start()
    yield media, al, client
    stop.set()
    client.close()
    thread.join(timeout=2)
    server.close()


def test_pcm_round_trip_and_resample():
    x = np.linspace(-1, 1, 101, dtype=np.float32)
    assert np.allclose(audio_link.from_pcm16(audio_link.to_pcm16(x)), x, atol=1e-4)
    assert len(audio_link.resample(np.zeros(22050, dtype=np.float32), 22050, 16000)) == 16000
    assert audio_link.to_mono(np.ones((4, 2))).shape == (4,)
    assert audio_link.to_mono(None).shape == (0,)


def test_streams_the_mic_as_mono_16_bit_chunks(link):
    media, _, client = link
    header, payload = protocol.receive(client)
    assert header['type'] == 'audio' and header['rate'] == protocol.AUDIO_RATE
    assert header['speaking'] is False
    assert len(payload) == 2 * int(protocol.AUDIO_RATE * protocol.AUDIO_CHUNK)
    samples = audio_link.from_pcm16(payload)
    assert 0.2 < np.abs(samples).max() < 0.26                 # the 0.25 tone, both channels averaged
    assert media.calls[0] == 'start_recording'


def test_say_plays_on_the_speaker_and_reports_played(link):
    media, al, client = link
    pcm = audio_link.to_pcm16(np.full(int(0.2 * 22050), 0.5, dtype=np.float32))
    client.sendall(protocol.say_request(pcm, 22050, id=7))
    speaking_seen, played = False, False
    deadline = time.monotonic() + 3.0
    while not played and time.monotonic() < deadline:
        header, _ = protocol.receive(client)
        speaking_seen |= header.get('speaking', False)
        played = header['type'] == 'played' and header['id'] == 7
    assert played and speaking_seen
    assert 'start_playing' in media.calls
    assert sum(len(p) for p in media.pushed) == int(0.2 * 16000)   # resampled to the speaker's rate
    assert np.allclose(media.pushed[0], 0.5, atol=1e-3)


def test_hush_restarts_the_output(link):
    media, al, client = link
    client.sendall(protocol.say_request(audio_link.to_pcm16(np.zeros(16000, np.float32)), id=1))
    time.sleep(0.2)
    client.sendall(protocol.pack({'type': 'hush'}))
    time.sleep(0.2)
    assert media.calls.count('start_playing') == 2 and 'stop_playing' in media.calls
    assert not al.speaking(time.monotonic() + audio_link.SPEAKING_TAIL + 0.01)


def test_hush_reports_queued_sound_as_played_at_once(link):
    _, al, client = link
    client.sendall(protocol.say_request(audio_link.to_pcm16(np.zeros(5 * 16000, np.float32)), id=3))
    time.sleep(0.1)
    t0 = time.monotonic()
    client.sendall(protocol.pack({'type': 'hush'}))
    while True:
        header, _ = protocol.receive(client)
        if header['type'] == 'played':
            break
    assert header['id'] == 3 and time.monotonic() - t0 < 0.5      # not after the 5 s of sound


def test_speaking_tail_is_an_option():
    al = audio_link.AudioLink(Media(), clock=lambda: 10.0, log=lambda *a: None, speaking_tail=1.5)
    al.busy_until = 9.0
    assert al.speaking(10.4) and not al.speaking(10.6)


def test_recording_stops_when_the_client_leaves_and_restarts_for_the_next():
    media = Media()
    al = audio_link.AudioLink(media, log=lambda *a: None)
    for _ in range(2):
        server, client = socket.socketpair()
        thread = threading.Thread(target=al.serve, args=(server,), daemon=True)
        thread.start()
        protocol.receive(client)                                   # streaming
        client.sendall(protocol.say_request(audio_link.to_pcm16(np.zeros(160, np.float32)), id=1))
        time.sleep(0.05)
        client.close()
        thread.join(timeout=2)
        server.close()
        assert not thread.is_alive() and not al.recording and not al.playing
    assert media.calls.count('start_recording') == 2 and media.calls.count('stop_recording') == 2
    assert media.calls.count('stop_playing') == 2


def test_laptop_end_reads_mic_and_waits_for_playback(monkeypatch):
    media = Media()
    server = socket.create_server(('127.0.0.1', 0))
    port = server.getsockname()[1]

    def serve_one():
        conn, _ = server.accept()
        audio_link.AudioLink(media, log=lambda *a: None).serve(conn)
        conn.close()

    threading.Thread(target=serve_one, daemon=True).start()
    reachy = speech.ReachyAudio('127.0.0.1', port)
    try:
        samples, speaking = reachy.read(timeout=2.0)
        assert samples is not None and len(samples) and not speaking
        pcm = audio_link.to_pcm16(np.zeros(1600, np.float32))   # 0.1 s
        t0 = time.monotonic()
        assert reachy.say(pcm, 16000)
        assert time.monotonic() - t0 >= 0.08
    finally:
        reachy.close()
        server.close()


def test_bridge_starts_the_audio_thread_only_with_an_audio_device(monkeypatch):
    import importlib.util
    import sys
    import types
    from pathlib import Path
    sdk = types.ModuleType('reachy_mini')
    sdk.ReachyMini = object
    monkeypatch.setitem(sys.modules, 'reachy_mini', sdk)
    spec = importlib.util.spec_from_file_location(
        'bridge_audio_test', Path(__file__).resolve().parents[1] / 'reachy_bridge' / 'bridge.py')
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    started = []
    monkeypatch.setattr(bridge.audio_link, 'run_server', lambda *a: started.append(a))
    lines = []
    no_audio = types.SimpleNamespace(media=types.SimpleNamespace(audio=None))
    assert bridge.start_audio(no_audio, 8107, log=lines.append) is None
    assert 'no audio device' in lines[0]
    assert bridge.start_audio(no_audio, 0) is None
    mini = types.SimpleNamespace(media=types.SimpleNamespace(audio=object()))
    bridge.start_audio(mini, 8107).join(timeout=1)
    assert started and started[0][1] == 8107


def test_audio_check_records_reports_and_beeps(tmp_path):
    import audio_check
    media = Media()
    audio, rate, channels = audio_check.record(media, 0.3)
    assert rate == 16000 and channels == 2 and len(audio) >= 0.2 * rate
    assert media.calls == ['start_recording', 'stop_recording']
    assert audio_check.report(audio, rate, channels)[-1].startswith(('microphones OK', 'no clear'))
    assert 'silent' in audio_check.report(np.zeros(16000, np.float32), rate)[-1]
    assert 'did not open' in audio_check.report(np.zeros(0, np.float32), rate)[0]
    speech_like = np.concatenate([np.zeros(8000, np.float32), audio[:8000] * 4])
    assert 'microphones OK' in audio_check.report(speech_like, rate)[-1]
    path = str(tmp_path / 'a.wav')
    audio_check.save_wav(path, audio, rate)
    assert speech.read_wav(path)[1] == rate
    audio_check.beep(media, seconds=0.05)
    assert media.calls[-2:] == ['start_playing', 'stop_playing'] and len(media.pushed[-1]) == 800


def test_gesture_over_the_audio_link(link):
    _, audio, client = link
    called = threading.Event()
    requests = []

    def request(action, angle):
        requests.append((action, angle))
        called.set()

    audio.gesture = request
    remote = speech.ReachyAudio.__new__(speech.ReachyAudio)
    remote.sock, remote.send_lock = client, threading.Lock()
    remote.gesture('look', -.2)
    assert called.wait(1.) and requests == [('look', -.2)]
