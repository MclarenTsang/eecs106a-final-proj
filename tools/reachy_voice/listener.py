"""Cut a stream of microphone audio into sentences, by loudness. numpy only.

    seg = Segmenter(rate=16000)
    for chunk in chunks:                     # float32 mono, any length
        for utterance in seg.feed(chunk):    # float32 mono, one sentence each
            text = transcribe(utterance)

    for u in seg.events(chunk):              # the same, plus early looks at short words
        u.audio, u.early, u.extended

A frame is speech when its RMS level is `ratio` times the background noise (tracked while it is
quiet) and above `floor`. A sentence starts after `start` s of speech, keeps `pre` s from before
that so its first word isn't clipped, and ends after `silence` s of quiet or at `longest` s.
Shorter than `shortest` s is a cough or a click and is dropped.

events() also gives an early look at a short start: after `quick_len` s or less of speech and
`quick_silence` s of quiet, the clip so far comes out with early=True, but the sentence goes on.
So a lone "stop" can be acted on 0.3 s sooner, while "Reachy, ... go to the bottle" still arrives
whole. The final sentence then says whether anything was said after the early clip (extended). Robots driving and people talking
nearby raise the noise estimate, so a sentence has to be louder than the room, not just loud.
"""
from collections import deque, namedtuple

import numpy as np


Utterance = namedtuple('Utterance', 'audio early extended')


class Segmenter:

    def __init__(self, rate=16000, frame=0.02, ratio=3.0, floor=0.006, start=0.12, silence=0.7,
                 pre=0.3, shortest=0.35, longest=8.0, adapt=0.05, quick_silence=0.4,
                 quick_len=0.8):
        self.rate = rate
        self.n = max(1, int(rate * frame))
        self.ratio, self.floor = ratio, floor
        self.start_frames = max(1, round(start / frame))
        self.silence_frames = max(1, round(silence / frame))
        self.quick_frames = max(1, round(min(quick_silence, silence) / frame))
        self.quick_len_frames = max(1, round(quick_len / frame))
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
        self.early_at = None                    # frames spoken when the early clip went out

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
        return [u.audio for u in self.events(samples) if not u.early]

    def events(self, samples):
        """Add audio; returns Utterances: whole sentences, and early clips of short starts."""
        self.buffer = np.concatenate([self.buffer, np.asarray(samples, dtype=np.float32).ravel()])
        out = []
        while len(self.buffer) >= self.n:
            frame, self.buffer = self.buffer[:self.n], self.buffer[self.n:]
            done = self._frame(frame)
            if done is not None:
                out.append(done)
        return out

    def _clip(self, frames):
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        return audio if len(audio) >= self.shortest * self.rate else None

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
        spoken = len(self.frames) - self.quiet
        if self.quiet < self.silence_frames and len(self.frames) < self.longest_frames:
            if (self.early_at is None and self.quiet == self.quick_frames and
                    spoken <= self.quick_len_frames):
                self.early_at = spoken
                audio = self._clip(self.frames[:spoken])
                return None if audio is None else Utterance(audio, True, False)
            return None
        early_at = self.early_at
        audio = self._clip(self.frames[:spoken])
        self._reset()
        if audio is None:
            return None
        return Utterance(audio, False, early_at is None or spoken > early_at)
