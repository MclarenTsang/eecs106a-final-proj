"""Cutting microphone audio into sentences (tools/reachy_voice/listener.py)."""
import numpy as np
from reachy_voice.listener import Segmenter

RATE = 16000


def noise(seconds, level=0.002, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * level).astype(np.float32)


def voice(seconds, level=0.1):
    t = np.arange(int(seconds * RATE)) / RATE
    # a vowel-ish buzz with a 4 Hz syllable rhythm that never quite goes silent
    return (level * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def feed_in_chunks(seg, audio, chunk=1600):
    out = []
    for i in range(0, len(audio), chunk):
        out += seg.feed(audio[i:i + chunk])
    return out


def test_one_sentence_between_silences():
    seg = Segmenter(RATE)
    audio = np.concatenate([noise(1.0), voice(1.5) + noise(1.5, seed=1), noise(1.0, seed=2)])
    out = feed_in_chunks(seg, audio)
    assert len(out) == 1
    assert 1.4 * RATE <= len(out[0]) <= 1.5 * RATE + 0.3 * RATE + 0.1 * RATE   # keeps ~0.3 s before


def test_two_sentences_and_a_click():
    seg = Segmenter(RATE)
    click = np.zeros(int(0.06 * RATE), dtype=np.float32) + 0.3
    audio = np.concatenate([noise(1.0), voice(1.0), noise(1.0, seed=1), click, noise(1.0, seed=2),
                            voice(0.8), noise(1.0, seed=3)])
    assert len(feed_in_chunks(seg, audio)) == 2


def test_quiet_room_noise_is_not_speech_even_when_it_gets_louder():
    seg = Segmenter(RATE)
    audio = np.concatenate([noise(2.0, 0.002), noise(3.0, 0.004, seed=1)])   # a fan starts up
    assert feed_in_chunks(seg, audio) == []


def test_a_long_monologue_is_cut_at_the_longest():
    seg = Segmenter(RATE, longest=3.0)
    out = feed_in_chunks(seg, np.concatenate([noise(1.0), voice(7.0), noise(1.0, seed=1)]))
    assert len(out) >= 2 and all(len(o) <= 3.0 * RATE + 1 for o in out)


def test_flush_drops_what_was_being_heard():
    seg = Segmenter(RATE)
    feed_in_chunks(seg, np.concatenate([noise(1.0), voice(0.8)]))
    seg.flush()                                        # Reachy started talking
    assert feed_in_chunks(seg, noise(1.0, seed=4)) == []
