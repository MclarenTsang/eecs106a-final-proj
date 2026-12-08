"""Where should Reachy look? Pure Python, no ROS.

BASELINE: point the head at the robot, but only move once the robot has
drifted `deadband` off the image centre. A moving camera blurs the tags, so
fewer, larger head moves give better fixes than constant small ones.

HeadTracker (below) adds, on top of pan_command:
  - it aims where the robot will be in LEAD_TIME s, from the twist in /state, so the robot
    stays in view through turns;
  - it keeps the command LIMIT_MARGIN inside the pan limit, so the head never rides its stop;
  - it pulls the command back so at least one floor anchor stays in view, or the camera pose
    goes stale (anchors given as a list of positions, no anchors: this step does nothing);
  - after LOST_AFTER s without a robot fix it sweeps around the current predicted bearing
    until a fix arrives, each pass wider up to SWEEP_MAX (search_pan covers start-up, before
    there is an estimate);
  - it works out `base_facing` from the camera pose, so nobody has to measure it: the camera's
    yaw minus the head yaw Reachy reports for the same frame, from the first anchor sighting.
    Without that yaw it falls back to the camera's yaw minus the commanded pan once the command
    has been steady for STEADY_FOR s. (A wrong starting value isn't safe to wait out: on
    2026-12-07 the default 90 deg was 235 deg off, the head turned away at once and never held
    still long enough to correct it.)

Still to do: the anchors are tested by bearing only, not by range or occlusion.
"""
import math

LEAD_TIME = 0.5                    # s ahead of now to aim
LIMIT_MARGIN = math.radians(10.0)  # stay this far inside the pan limit
LOST_AFTER = 1.0                   # s without a robot fix before the head starts to sweep
STEADY_FOR = 1.0                   # s of an unchanged command before base_facing is re-estimated
VIEW_MARGIN = math.radians(5.0)    # keep the robot and the anchor this far inside the view edge
# Widest lost-robot sweep either side of the predicted bearing. Without a cap the sweep kept
# widening: after ~10 min with Reachy off it went limit to limit every 6 s, far too fast.
SWEEP_MAX = math.radians(60.0)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pan_command(robot_xy, camera_xy, base_facing, last_cmd,
                deadband=math.radians(15.0), limit=math.radians(155.0)):
    """Head pan (rad, relative to Reachy's base facing) to command now.

    Returns `last_cmd` unchanged while the robot is within `deadband` of it.
    """
    bearing = math.atan2(robot_xy[1] - camera_xy[1], robot_xy[0] - camera_xy[0])
    want = wrap(bearing - base_facing)
    if abs(wrap(want - last_cmd)) <= deadband:
        return last_cmd
    return max(-limit, min(limit, want))


def search_pan(t, amplitude=math.radians(60.0), period=12.0):
    """Slow side-to-side sweep for when nobody knows where the robot is. `t` in seconds."""
    return amplitude * math.sin(2.0 * math.pi * t / period)


def load_anchors(path):
    """Anchor tag positions [(x, y), ...] in W, from tags.yaml (the file perception_node loads)."""
    import yaml                     # here, so run_sim works without PyYAML unless anchors are used

    with open(path) as f:
        return [(float(t['x']), float(t['y'])) for t in yaml.safe_load(f)['anchor_tags'].values()]


def lead_point(xy, yaw, v, lead=LEAD_TIME):
    """Where a robot at `xy` heading `yaw` is after `lead` s at speed `v`."""
    return (xy[0] + v * lead * math.cos(yaw), xy[1] + v * lead * math.sin(yaw))


def keep_anchor(target, want, camera_xy, base_facing, anchors, view, limit,
                margin=VIEW_MARGIN):
    """Pan nearest `target` that keeps the robot (at pan `want`) and some anchor in view.

    Both must lie within view/2 - margin of the camera axis, and the pan within +-limit. Returns
    `target` unchanged when there are no anchors or no pan manages it, so the robot wins.
    """
    half = view / 2.0 - margin
    want = target + wrap(want - target)             # same turn as target: no wrap inside a range
    best = None
    for ax, ay in anchors:
        bearing = wrap(math.atan2(ay - camera_xy[1], ax - camera_xy[0]) - base_facing)
        bearing = target + wrap(bearing - target)
        lo = max(want - half, bearing - half, -limit)
        hi = min(want + half, bearing + half, limit)
        if lo <= hi:
            pan = max(lo, min(hi, target))
            if best is None or abs(pan - target) < abs(best - target):
                best = pan
    return target if best is None else best


def sweep_pan(centre, tau, limit, step=math.radians(20.0), period=6.0, widest=SWEEP_MAX):
    """Outward sweep around `centre`, `tau` s in: each pass of `period` s is `step` wider,
    up to `widest`."""
    amplitude = min(widest, step * (1 + int(tau // period)))
    return max(-limit, min(limit, centre + amplitude * math.sin(2.0 * math.pi * tau / period)))


class HeadTracker:
    """The head tracker's state and logic. head_tracker_node feeds it messages; time is passed in.

        tracker = HeadTracker(base_facing=math.pi / 2, anchors=load_anchors('tags.yaml'))
        tracker.on_fix(t)                      # /eye/robot_fix arrived
        tracker.on_camera(t, camera_yaw)       # /eye/camera_pose arrived
        pan = tracker.update(t, (x, y, yaw), v, camera_xy)    # 10 Hz, from /state
    """

    def __init__(self, base_facing=math.pi / 2, deadband=math.radians(15.0),
                 limit=math.radians(155.0), anchors=(), view=math.radians(75.0), t0=0.0):
        self.base_facing = base_facing
        self.deadband = deadband
        self.limit = max(0.0, limit - LIMIT_MARGIN)
        self.anchors = list(anchors)
        self.view = view
        self.t0 = t0
        self.cmd = 0.0
        self.last_fix = t0
        self.steady_since = t0
        self.lost_at = None

    def on_fix(self, t):
        self.last_fix = t

    def on_camera(self, t, camera_yaw, head_yaw=None):
        """The camera's yaw in W is base_facing + pan.

        `head_yaw`: the pan Reachy reported for the frame the pose came from. With it base_facing
        follows at once; without it, only once the commanded pan has settled.
        """
        if head_yaw is not None:
            self.base_facing = wrap(camera_yaw - head_yaw)
        elif t - self.steady_since >= STEADY_FOR:
            self.base_facing = wrap(camera_yaw - self.cmd)

    def update(self, t, robot, v, camera_xy):
        """The pan to command at time t. `robot` is (x, y, yaw) from /state, or None before it."""
        if robot is None or camera_xy is None:
            cmd = search_pan(t - self.t0, amplitude=min(math.radians(60.0), self.limit))
        else:
            ahead = lead_point(robot[:2], robot[2], v)
            want = wrap(math.atan2(ahead[1] - camera_xy[1], ahead[0] - camera_xy[0])
                        - self.base_facing)
            if t - self.last_fix > LOST_AFTER:
                if self.lost_at is None:
                    self.lost_at = t
                centre = max(-self.limit, min(self.limit, want))
                cmd = sweep_pan(centre, t - self.lost_at, self.limit)
            else:
                self.lost_at = None
                cmd = pan_command(ahead, camera_xy, self.base_facing, self.cmd, self.deadband,
                                  self.limit)
                if self.anchors:
                    cmd = keep_anchor(cmd, want, camera_xy, self.base_facing, self.anchors,
                                      self.view, self.limit)
        if cmd != self.cmd:
            self.steady_since = t
        self.cmd = cmd
        return cmd
