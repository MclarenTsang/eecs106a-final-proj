"""Check Reachy's microphones and speaker before trying the voice commands. Runs on Reachy.

    python audio_check.py                        # record 3 s, report the level, play a beep
    python audio_check.py --seconds 5 --no-beep
    python audio_check.py --media-backend gstreamer_no_video   # audio only, beside a running bridge

Run it twice: with bridge.py stopped, then with bridge.py running. Talk during the recording.
It saves what it heard to audio_check.wav (copy it to the laptop to listen), prints the level,
and plays a short beep on the speaker. It does not move the robot.

What the results mean:
  - "silent" or no samples: the mics did not open. If this happens only while bridge.py runs,
    the bridge's camera session may hold the audio device; run the voice audio in its own
    process instead (this script with --media-backend shows whether that works).
  - level well above the quiet part while you talk: the mics work; the voice tool will hear you.
  - you hear the beep: the speaker works.
"""
import argparse
import time
import wave

import numpy as np

import audio_link


def record(media, seconds, clock=time.monotonic):
    """float32 mono samples from the mics for about `seconds`, and the input rate."""
    rate = int(media.get_input_audio_samplerate()) or 16000
    media.start_recording()
    pieces, channels = [], 0
    try:
        end = clock() + seconds
        while clock() < end:
            sample = media.get_audio_sample()
            if sample is None or isinstance(sample, (bytes, bytearray)):
                time.sleep(0.01)
                continue
            data = np.asarray(sample, dtype=np.float32)
            channels = data.shape[1] if data.ndim == 2 else 1
            pieces.append(audio_link.to_mono(data))
    finally:
        media.stop_recording()
    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    return audio, rate, channels


def report(audio, rate, channels=0):
    """Lines describing the recording."""
    if not len(audio):
        return ['no samples at all: the microphones did not open']
    frame = max(1, int(0.05 * rate))
    n = len(audio) // frame * frame
    levels = np.sqrt(np.mean(audio[:n].reshape(-1, frame) ** 2, axis=1)) if n else np.zeros(1)
    quiet, loud = float(np.percentile(levels, 10)), float(np.percentile(levels, 95))
    lines = [f'{len(audio) / rate:.1f} s at {rate} Hz, {channels or "?"} channel(s)',
             f'level: quiet {quiet:.4f}, loud {loud:.4f}, peak {float(np.abs(audio).max()):.3f}']
    if loud < 1e-4:
        lines.append('silent: the microphones gave only zeros')
    elif loud < 3 * max(quiet, 1e-4):
        lines.append('no clear speech: talk during the recording, closer to Reachy')
    else:
        lines.append('microphones OK: speech is well above the background')
    return lines


def save_wav(path, audio, rate):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio_link.to_pcm16(audio))


def beep(media, seconds=0.5, freq=440.0, level=0.3):
    rate = int(media.get_output_audio_samplerate()) or 16000
    t = np.arange(int(seconds * rate)) / rate
    tone = (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    media.start_playing()
    try:
        media.push_audio_sample(tone)
        time.sleep(seconds + 0.3)
    finally:
        media.stop_playing()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seconds', type=float, default=3.0)
    parser.add_argument('--out', default='audio_check.wav')
    parser.add_argument('--no-beep', action='store_true')
    parser.add_argument('--media-backend', default=None,
                        help="the SDK's media_backend, e.g. gstreamer_no_video (default: the SDK's)")
    args = parser.parse_args(argv)

    from reachy_mini import ReachyMini
    kwargs = {'automatic_body_yaw': False}
    if args.media_backend:
        kwargs['media_backend'] = args.media_backend
    with ReachyMini(**kwargs) as mini:
        media = mini.media
        if media is None or getattr(media, 'audio', None) is None:
            print('this SDK session has no audio device')
            return 1
        print(f'recording {args.seconds:.0f} s: talk now')
        audio, rate, channels = record(media, args.seconds)
        for line in report(audio, rate, channels):
            print(line)
        if len(audio):
            save_wav(args.out, audio, rate)
            print(f'saved {args.out}')
        if not args.no_beep:
            print('playing a beep: you should hear it')
            beep(media)
    return 0 if len(audio) else 1


if __name__ == '__main__':
    raise SystemExit(main())
