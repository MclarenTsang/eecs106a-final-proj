"""Cut a stream of microphone audio into sentences, by loudness. numpy only.

    seg = Segmenter(rate=16000)
    for chunk in chunks:                     # float32 mono, any length
        for utterance in seg.feed(chunk):    # float32 mono, one sentence each
            text = transcribe(utterance)

A frame is speech when its RMS level is `ratio` times the background noise (tracked while it is
quiet) and above `floor`. A sentence starts after `start` s of speech, keeps `pre` s from before
that so its first word isn't clipped, and ends after `silence` s of quiet or at `longest` s.
Shorter than `shortest` s is a cough or a click and is dropped. Robots driving and people talking
nearby raise the noise estimate, so a sentence has to be louder than the room, not just loud.
"""
from collections import deque

import numpy as np


class Segmenter:

    def __init__(self, rate=16000, frame=0.02, ratio=3.0, floor=0.006, start=0.12, silence=0.7,
                 pre=0.3, shortest=0.35, longest=8.0, adapt=0.05):
        self.rate = rate
        self.n = max(1, int(rate * frame))
        self.ratio, self.floor = ratio, floor
        self.start_frames = max(1, round(start / frame))
        self.silence_frames = max(1, round(silence / frame))
        self.shortest = shortest
        self.longest_frames = max(1, round(longest / frame))
        self.adapt = adapt
        self.noise = None                       # background RMS
        self.pre = deque(maxlen=max(1, round(pre / frame)))
        self.buffer = np.zeros(0, dtype=np.float32)
        self._reset()

    def _reset(self):
        self.frames = []                        # the sentence so far, once it has started
        self.loud = 0                           # loud frames in a row before it starts
        self.quiet = 0                          # quiet frames in a row since it started
        self.active = False

    def threshold(self):
        noise = self.floor / self.ratio if self.noise is None else self.noise
        return max(self.floor, self.ratio * noise)

    def flush(self):
        """Forget what is being heard (e.g. Reachy is talking). Keeps the noise estimate."""
        self.pre.clear()
        self.buffer = np.zeros(0, dtype=np.float32)
        self._reset()

    def feed(self, samples):
        """Add audio; returns the sentences that ended in it (a list, usually empty)."""
        self.buffer = np.concatenate([self.buffer, np.asarray(samples, dtype=np.float32).ravel()])
        out = []
        while len(self.buffer) >= self.n:
            frame, self.buffer = self.buffer[:self.n], self.buffer[self.n:]
            done = self._frame(frame)
            if done is not None:
                out.append(done)
        return out

    def _frame(self, frame):
        level = float(np.sqrt(np.mean(frame ** 2)))
        loud = level > self.threshold()
        if not self.active:
            if not loud:
                # Only quiet frames teach the noise level, so speech doesn't raise it.
                self.noise = level if self.noise is None else \
                    (1 - self.adapt) * self.noise + self.adapt * level
                self.loud = 0
                self.pre.append(frame)
                return None
            self.loud += 1
            self.pre.append(frame)
            if self.loud < self.start_frames:
                return None
            self.active = True
            self.frames = list(self.pre)
            self.pre.clear()
            return None
        self.frames.append(frame)
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet < self.silence_frames and len(self.frames) < self.longest_frames:
            return None
        frames = self.frames[:len(self.frames) - self.quiet] if self.quiet else self.frames
        self._reset()
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        return audio if len(audio) >= self.shortest * self.rate else None
