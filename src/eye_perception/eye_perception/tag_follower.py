"""Turn Reachy's head to keep the robot's tag in the middle of the image. No map, no anchors.

For bench tests and demos: it shows Reachy following the TurtleBot before the floor anchors,
calibration and EKF are set up. The full system (head_tracker_node) points at the EKF's /state
instead, which needs a floor anchor in view.

Each frame comes with the head yaw at capture (/eye/head_yaw). The tag's horizontal offset from
the image centre gives its bearing relative to the camera axis, so

    robot direction = head yaw at capture + atan((cx - u) / fx)

in the same frame as /eye/head_cmd: rad, relative to Reachy's base, counter-clockwise positive.
Using the yaw at capture (not the latest) means a frame taken mid-turn doesn't cause overshoot.

Aim ahead: the tag is only read in some frames when the robot moves (blur), so the head aims
`lead` s ahead, using how fast the robot's direction has been changing.

Lost: after `lost_after` s without the tag it sweeps back and forth around where the tag was last
seen, a bit wider each pass, until it finds it again.

Safety: the head stays within +-pan_range of where it pointed when the follower started, moves
at most max_step per frame, and ignores misses under the deadband.
"""
import math

MAX_RATE = math.radians(90.0)   # rad/s; faster than this is a bad reading, not the robot


def bearing(u, fx, cx):
    """Direction of image column u from the camera axis, rad. Left of centre is positive."""
    return math.atan2(cx - u, fx)


class TagFollower:

    def __init__(self, pan_range=math.radians(75.0), deadband=math.radians(3.0), gain=0.7,
                 max_step=math.radians(15.0), lead=0.3, lost_after=1.0,
                 sweep_step=math.radians(20.0), sweep_period=4.0):
        self.pan_range = pan_range
        self.deadband = deadband
        self.gain = gain
        self.max_step = max_step
        self.lead = lead
        self.lost_after = lost_after
        self.sweep_step = sweep_step
        self.sweep_period = sweep_period
        self.centre = None      # head yaw when the follower first saw a frame
        self.cmd = None         # last command
        self.seen_at = None     # time the tag was last seen (or the first frame)
        self.seen_dir = None    # robot direction then
        self.rate = 0.0         # how fast the robot's direction is changing, rad/s

    def update(self, t, head_yaw, u, fx, cx):
        """New command for a frame taken at time t (s) and head_yaw, tag at column u (None: no tag).

        Returns the pan to command, or None to leave the head where it is.
        """
        if self.centre is None:
            self.centre = self.cmd = self.seen_dir = head_yaw
            self.seen_at = t
        if u is None:
            return self.search(t)
        direction = head_yaw + bearing(u, fx, cx)
        dt = t - self.seen_at
        if 0.0 < dt <= self.lost_after:
            r = max(-MAX_RATE, min(MAX_RATE, (direction - self.seen_dir) / dt))
            self.rate = 0.5 * self.rate + 0.5 * r          # one reading is noisy, smooth it
        elif dt > self.lost_after:
            self.rate = 0.0
        self.seen_at, self.seen_dir = t, direction
        return self.move_toward(direction + self.lead * self.rate, self.gain, self.deadband)

    def search(self, t):
        """Hold still for lost_after s, then sweep around where the tag was last seen."""
        tau = t - self.seen_at - self.lost_after
        if tau < 0.0:
            return None
        amplitude = self.sweep_step * (1 + int(tau // self.sweep_period))
        target = self.seen_dir + amplitude * math.sin(2.0 * math.pi * tau / self.sweep_period)
        return self.move_toward(target, 1.0, 0.0)

    def move_toward(self, target, gain, deadband):
        target = max(self.centre - self.pan_range, min(self.centre + self.pan_range, target))
        error = target - self.cmd
        if abs(error) < deadband or error == 0.0:
            return None
        step = max(-self.max_step, min(self.max_step, gain * error))
        self.cmd += step
        return self.cmd


def tag_column(found, robot_ids):
    """x pixel of the biggest robot tag in `found` ({id: 4x2 corners}), or None."""
    best, best_area = None, 0.0
    for i, c in found.items():
        if i not in robot_ids:
            continue
        xs, ys = [p[0] for p in c], [p[1] for p in c]
        area = 0.5 * abs(sum(xs[k] * ys[k - 1] - xs[k - 1] * ys[k] for k in range(4)))
        if area > best_area:
            best, best_area = sum(xs) / 4.0, area
    return best
