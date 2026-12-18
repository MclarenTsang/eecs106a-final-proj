"""Speech to text (faster-whisper), text to speech (the laptop's own voice), and Eve's audio.

    stt = Transcriber('base.en')                   # downloaded on first use, then offline
    stt('...')                                     # float32 mono 16 kHz -> text
    pcm, rate = synthesize('I see a cup.')         # 16-bit mono WAV data from the OS voice
    reachy = ReachyAudio('reachy-mini')            # the bridge's audio port (audio_link.py)
    reachy.say(pcm, rate)                          # plays on Eve's speaker, waits until done
    reachy.hush()                                  # cuts it short; say() returns at once

Text to speech uses what the operating system already has: `say` on macOS, System.Speech on
Windows, espeak-ng (or espeak) on Linux. Nothing to install there. synthesize() returns None when
there is none, and raises SpeechError when it is there but fails.
"""
import os
import platform
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'reachy_bridge'))
import protocol  # noqa: E402  (reachy_bridge/protocol.py: standard library only)

# Words Whisper is likely to get wrong without a hint, for the names in this room.
PROMPT = ('Eve, what do you see, go to the bottle, the cup, the mug, the laptop, the apple, '
          'the orange, the banana, the umbrella, the phone, the ball, the chair, the backpack, stop. '
          'Introduce yourself. How many bottles do you see? Closest, come back, never mind.')


class SpeechError(RuntimeError):
    """The text-to-speech program ran but gave no usable audio."""


class Transcriber:
    """faster-whisper on the CPU. `model` is a size ('tiny.en', 'base.en', 'small.en') or a folder."""

    def __init__(self, model='base.en', threads=0):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SystemExit('pip install -r tools/reachy_voice/requirements.txt '
                             '(faster-whisper is needed for speech recognition)') from exc
        self.model = WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=threads)

    def __call__(self, audio, rate=protocol.AUDIO_RATE):
        if rate != 16000:
            n = int(round(len(audio) * 16000 / rate))
            audio = np.interp(np.arange(n) * rate / 16000, np.arange(len(audio)), audio)
        segments, _ = self.model.transcribe(np.asarray(audio, dtype=np.float32), language='en',
                                            beam_size=3, vad_filter=False,
                                            condition_on_previous_text=False,
                                            initial_prompt=PROMPT)
        return ' '.join(segment.text.strip() for segment in segments).strip()


def _tts_command(text, path):
    system = platform.system()
    if system == 'Darwin':
        # Without --file-format, `say` may write AIFF data whatever the file is called.
        return ['say', '-o', path, '--file-format=WAVE', '--data-format=LEI16@16000', text]
    if system == 'Windows':
        quoted = text.replace("'", "''")
        script = ('Add-Type -AssemblyName System.Speech; '
                  '$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                  f"$s.SetOutputToWaveFile('{path}'); $s.Speak('{quoted}'); $s.Dispose()")
        return ['powershell', '-NoProfile', '-NonInteractive', '-Command', script]
    for exe in ('espeak-ng', 'espeak'):
        if shutil.which(exe):
            return [exe, '-w', path, text]
    return None


def read_wav(path):
    """(mono 16-bit PCM bytes, rate) from a WAV file."""
    with wave.open(path, 'rb') as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f'expected 16-bit audio, got {8 * width}-bit')
    samples = np.frombuffer(data, dtype='<i2')
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype('<i2')
    return samples.tobytes(), rate


def synthesize(text):
    """(mono 16-bit PCM bytes, rate) saying `text`, or None if this computer has no voice.
    Raises SpeechError, with the reason, if the voice program fails or writes something unreadable."""
    fd, path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)
    try:
        cmd = _tts_command(text, path)
        if cmd is None:
            return None
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        except subprocess.CalledProcessError as err:
            detail = (err.stderr or b'').decode(errors='replace').strip().splitlines()
            raise SpeechError(f'{cmd[0]} failed (exit {err.returncode})'
                              + (f': {detail[-1]}' if detail else '')) from err
        except (OSError, subprocess.SubprocessError) as err:
            raise SpeechError(f'{cmd[0]} did not run: {err}') from err
        try:
            return read_wav(path)
        except (OSError, EOFError, wave.Error, ValueError) as err:
            raise SpeechError(f'{cmd[0]} wrote audio this tool cannot read ({err})') from err
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


class ReachyAudio:
    """The laptop end of audio_link.py: Eve's mics in, Eve's speaker out."""

    def __init__(self, host, port=protocol.AUDIO_PORT, timeout=5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(None)
        self.chunks = queue.Queue(maxsize=200)  # (float32 mono, speaking); ~20 s, oldest dropped
        self.played = set()
        self.cond = threading.Condition()
        self.closed = False
        self.next_id = 0
        self.send_lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True, name='reachy-audio').start()

    def _read(self):
        try:
            while True:
                header, payload = protocol.receive(self.sock)
                if header.get('type') == 'audio':
                    samples = np.frombuffer(payload[:len(payload) // 2 * 2],
                                            dtype='<i2').astype(np.float32) / 32768.0
                    if self.chunks.full():
                        self.chunks.get_nowait()
                    self.chunks.put((samples, bool(header.get('speaking'))))
                elif header.get('type') == 'played':
                    with self.cond:
                        self.played.add(header.get('id'))
                        self.cond.notify_all()
        except (ConnectionError, OSError, ValueError):
            pass
        finally:
            with self.cond:
                self.closed = True
                self.cond.notify_all()
            self.chunks.put((None, False))      # wakes the reader of chunks

    def read(self, timeout=1.0):
        """(float32 mono samples, Eve is speaking), or (None, False) once disconnected."""
        try:
            return self.chunks.get(timeout=timeout)
        except queue.Empty:
            return np.zeros(0, dtype=np.float32), False

    def _send(self, data):
        with self.send_lock:
            self.sock.sendall(data)

    def say(self, pcm, rate, wait=True):
        """Play mono 16-bit PCM on Eve's speaker. With wait, return once it has played."""
        with self.cond:
            self.next_id += 1
            id = self.next_id
        self._send(protocol.say_request(pcm, rate, id))
        if not wait:
            return True
        deadline = time.monotonic() + len(pcm) / 2 / rate + 3.0
        with self.cond:
            while id not in self.played and not self.closed:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.cond.wait(left)
            self.played.discard(id)
        return not self.closed

    def gesture(self, action, angle=0.):
        self._send(protocol.pack({'type': 'gesture', 'action': action, 'angle': angle}))

    def hush(self):
        self._send(protocol.pack({'type': 'hush'}))

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
