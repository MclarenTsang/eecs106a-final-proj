"""Small, temporary expressions using the existing SDK connection. Angles are radians."""
import math
import threading

import numpy as np


class Expressions:
    def __init__(self, mini):
        self.mini = mini
        self.motion = threading.Lock()
        self.tracking = threading.Event()

    def request(self, action, angle=0.):
        """Never queue old gestures or block the audio thread."""
        if action not in ('nod', 'shake', 'look', 'celebrate'):
            return
        if not isinstance(angle, (float, int)) or abs(angle) > math.pi or not math.isfinite(angle):
            return
        if self.tracking.is_set() or not self.motion.acquire(blocking=False):
            return
        threading.Thread(target=self._run, args=(action, angle), daemon=True).start()

    def _run(self, action, angle):
        try:
            self.play(action, angle)
        except Exception as exc:  # Keep the camera and audio alive after an SDK failure.
            print(f'gesture skipped: {exc}')
        finally:
            self.motion.release()

    def play(self, action, angle):
        original = np.array(self.mini.get_current_head_pose(), dtype=float, copy=True)
        if original.shape != (4, 4) or not np.isfinite(original).all():
            return
        rest = None
        if action == 'celebrate':
            rest = np.array(self.mini.get_present_antenna_joint_positions(), dtype=float)
            if rest.shape != (2,) or not np.isfinite(rest).all():
                return
        # Short nod, side-to-side shake, glance/nod, or two bobs with an antenna wiggle.
        # Respect the tracker: restore the original pose before handing control back.
        glance = max(-.21, min(.21, angle))
        steps = {'nod': [(0., .06, 0.)],
                 'shake': [(.08, 0., 0.), (-.08, 0., 0.)],
                 'look': [(glance, .05, 0.), (glance, 0., 0.)],
                 'celebrate': [(0., .05, .22), (0., 0., -.22), (0., .05, .22)]}
        try:
            for yaw, pitch, wiggle in steps[action]:
                if self.tracking.is_set():
                    break
                c, s = math.cos(yaw), math.sin(yaw)
                u, v = math.cos(pitch), math.sin(pitch)
                pose = original.copy()
                pose[:3, :3] = (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                                @ original[:3, :3] @ np.array([[u, 0, v], [0, 1, 0], [-v, 0, u]]))
                antenna = None if rest is None else rest + [wiggle, -wiggle]
                self.mini.goto_target(head=pose, antennas=antenna, duration=.20)
        finally:
            self.mini.goto_target(head=original, antennas=rest, duration=.20)
