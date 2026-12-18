"""Reachy's microphones and speaker over TCP, for the voice commands (tools/voice_command.py).

bridge.py runs this beside the camera stream, on its own port (protocol.AUDIO_PORT), with the
same SDK session: it does not open a second connection to the robot. One client at a time, like
the camera.

    mic      mini.media.get_audio_sample() -> mono 16-bit PCM -> "audio" messages
    speaker  "say" messages -> mini.media.push_audio_sample() -> "played" when done

Audio messages carry a "speaking" flag while the speaker plays and for `speaking_tail` s after
(bridge.py --speaking-tail), so the client can ignore Reachy hearing itself. No speech recognition happens here: the robot's
CPU is busy encoding camera frames, and Whisper runs much faster on the laptop.
"""
import socket
import threading
import time

import numpy as np
import protocol

SPEAKING_TAIL = 0.4      # s after playback ends that the mics may still hear it (echo, latency)


def to_mono(samples):
    """float32 [n] or [n, channels] -> float32 [n]. None or empty -> empty."""
    if samples is None:
        return np.zeros(0, dtype=np.float32)
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data.reshape(-1)


def to_pcm16(samples):
    """float32 in [-1, 1] -> little-endian 16-bit bytes."""
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()


def from_pcm16(data):
    """little-endian 16-bit bytes -> float32 in [-1, 1]."""
    return np.frombuffer(data[:len(data) // 2 * 2], dtype='<i2').astype(np.float32) / 32768.0


def resample(samples, rate_in, rate_out):
    """Linear resampling. Good enough for speech; no SciPy on the robot needed."""
    if rate_in == rate_out or not len(samples):
        return samples
    n = max(1, int(round(len(samples) * rate_out / rate_in)))
    t = np.arange(n) * (rate_in / rate_out)
    return np.interp(t, np.arange(len(samples)), samples).astype(np.float32)


class AudioLink:
    """Serves one client at a time over `conn`. `media` is mini.media (or a stand-in in tests)."""

    def __init__(self, media, clock=time.monotonic, log=print, speaking_tail=SPEAKING_TAIL, gesture=None):
        self.media = media
        self.gesture = gesture
        self.speaking_tail = float(speaking_tail)
        self.clock = clock
        self.log = log
        self.lock = threading.Lock()
        self.busy_until = 0.0           # clock time the speaker finishes the queued sound
        self.pending = []               # (finish time, id) of say messages not yet reported
        self.in_rate = int(media.get_input_audio_samplerate()) or protocol.AUDIO_RATE
        self.out_rate = int(media.get_output_audio_samplerate()) or protocol.AUDIO_RATE
        self.recording = self.playing = False

    def speaking(self, now=None):
        now = self.clock() if now is None else now
        with self.lock:
            return now < self.busy_until + self.speaking_tail

    def play(self, pcm, rate, id=0):
        """Queue mono 16-bit PCM for the speaker. Returns the clock time it should be done."""
        samples = resample(from_pcm16(pcm), int(rate), self.out_rate)
        if not self.playing:
            self.media.start_playing()
            self.playing = True
        if len(samples):
            self.media.push_audio_sample(samples)
        now = self.clock()
        with self.lock:
            self.busy_until = max(self.busy_until, now) + len(samples) / self.out_rate
            self.pending.append((self.busy_until, id))
            return self.busy_until

    def hush(self):
        """Stop what is playing: restart the output, which drops its queue. Everything queued
        counts as played now, so the client stops waiting for it."""
        if self.playing:
            self.media.stop_playing()
            self.media.start_playing()
        with self.lock:
            now = self.clock()
            self.busy_until = now
            self.pending = [(min(t, now), id) for t, id in self.pending]

    def finished(self, now=None):
        """ids of say messages whose sound has played by now."""
        now = self.clock() if now is None else now
        with self.lock:
            done = [id for t, id in self.pending if t <= now]
            self.pending = [(t, id) for t, id in self.pending if t > now]
        return done

    def serve(self, conn, stop=None):
        """Stream the mic to `conn` and play what it sends, until it closes or `stop` is set."""
        stop = stop or threading.Event()
        send_lock = threading.Lock()

        def send(header, payload=b''):
            with send_lock:
                conn.sendall(protocol.pack(header, payload))

        def listen():
            try:
                while not stop.is_set():
                    header, payload = protocol.receive(conn)
                    if header.get('type') == 'say':
                        self.play(payload, header.get('rate', protocol.AUDIO_RATE),
                                  header.get('id', 0))
                    elif header.get('type') == 'gesture' and self.gesture is not None:
                        self.gesture(header.get('action'), header.get('angle', 0.))
                    elif header.get('type') == 'hush':
                        self.hush()
            except (ConnectionError, OSError, ValueError):
                pass
            finally:
                stop.set()

        if not self.recording:
            self.media.start_recording()
            self.recording = True
        listener = threading.Thread(target=listen, daemon=True, name='audio-listen')
        listener.start()
        chunk = max(1, int(self.in_rate * protocol.AUDIO_CHUNK))
        buffered = np.zeros(0, dtype=np.float32)
        try:
            while not stop.is_set():
                sample = self.media.get_audio_sample()
                if sample is None or isinstance(sample, (bytes, bytearray)):
                    time.sleep(0.01)
                else:
                    buffered = np.concatenate([buffered, to_mono(sample)])
                while len(buffered) >= chunk:
                    piece = resample(buffered[:chunk], self.in_rate, protocol.AUDIO_RATE)
                    buffered = buffered[chunk:]
                    send({'type': 'audio', 'rate': protocol.AUDIO_RATE,
                          'speaking': self.speaking()}, to_pcm16(piece))
                for id in self.finished():
                    send({'type': 'played', 'id': id})
        except (ConnectionError, OSError):
            pass
        finally:
            stop.set()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            listener.join(timeout=1.0)
            self._release()

    def _release(self):
        """The client is gone: stop the mic and speaker until the next one connects."""
        for name, flag in (('stop_recording', 'recording'), ('stop_playing', 'playing')):
            if getattr(self, flag):
                try:
                    getattr(self.media, name)()
                except Exception as err:            # noqa: BLE001  the next client restarts it
                    self.log(f'audio: {name} failed: {err!r}')
                setattr(self, flag, False)
        with self.lock:
            self.pending = []
            self.busy_until = 0.0


def run_server(media, port=protocol.AUDIO_PORT, log=print, speaking_tail=SPEAKING_TAIL, gesture=None):
    """Accept audio clients on `port` forever, one at a time. Meant for a daemon thread."""
    server = socket.create_server(('0.0.0.0', port))
    link = AudioLink(media, log=log, speaking_tail=speaking_tail, gesture=gesture)
    log(f'audio: waiting for the voice client on port {port}')
    while True:
        conn, addr = server.accept()
        log(f'audio: connected {addr}')
        try:
            link.serve(conn)
        except Exception as err:                    # noqa: BLE001  keep serving the next client
            log(f'audio: client failed: {err!r}')
        finally:
            conn.close()
            log('audio: disconnected')
