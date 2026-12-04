"""Run at most one camera inference and keep its mission and capture identity."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameTag:
    mission: int
    stamp_ns: int


class VisionWorker:
    def __init__(self, infer, *, prepare=None):
        self._infer = infer
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='eye-owlv2')
        self._preparation = self._executor.submit(prepare) if prepare is not None else None
        self._pending = None

    def ready(self):
        if self._preparation is None:
            return True
        if not self._preparation.done():
            return False
        self._preparation.result()
        self._preparation = None
        return True

    @property
    def busy(self):
        return self._pending is not None

    def submit(self, tag, *args):
        if self.busy or not self.ready():
            return False
        self._pending = tag, self._executor.submit(self._infer, *args)
        return True

    def poll(self, mission, scan_start_ns, now_ns, max_frame_age_ns):
        if self._pending is None or not self._pending[1].done():
            return None
        tag, future = self._pending
        self._pending = None
        if (tag.mission == mission and tag.stamp_ns >= scan_start_ns and
                0 <= now_ns - tag.stamp_ns <= max_frame_age_ns):
            return future.result()
        return None

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
