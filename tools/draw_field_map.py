"""Draw the field map (LiDAR map + what Reachy sees + the robot) from a simulator run or recording.

    python tools/draw_field_map.py --scenario hidden_box --out map.png [--video map.mp4]
    python tools/draw_field_map.py run.npz --out map.png --video map.mp4 --laser 0.0 0.0 0.0

The picture is eye_bringup/field_map.py, the same renderer field_map_node runs live. A recording is
walked in arrival order through the stack (tools/replay.py), which supplies the EKF pose and the
plan, and through a FieldMap. `--out` is the last frame; `--video` is an MP4 with a frame every
0.2 s of recording time. The LiDAR layer covers the arena plus --margin metres all round.

In the picture the LiDAR is mapped at the EKF pose, which is odometry corrected by Reachy's camera
fixes. The grey dashed trail is where odometry alone would have put the robot.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from replay import replay  # noqa: E402  (also sets up the package paths)
from recording import Recording  # noqa: E402
import run_sim  # noqa: E402
from eye_bringup.field_map import FieldMap, write  # noqa: E402
from eye_sim.scenarios import SCENARIOS  # noqa: E402

FRAME_PERIOD = 0.2                 # s of recording time between video frames
FPS = 10


def arena_of(rec):
    """Arena size: from the recording's meta, else from its first grid, else the real arena."""
    if rec.meta.get('arena'):
        return tuple(rec.meta['arena'])
    if rec.count('grid'):
        ny, nx = rec.data['grid']['data'][0].shape
        return nx * rec.grid_resolution, ny * rec.grid_resolution
    return 2.0, 1.5


class Painter:
    """Feeds a FieldMap from replay()'s events and writes video frames as time goes by."""

    def __init__(self, fm, rec, video=None):
        self.fm, self.rec, self.video_path = fm, rec, video
        self.writer = None
        self.frames = 0
        self.next_frame = self.last_t = None
        self.state_stamp = None
        self.points = None
        eye = rec.meta.get('eye')
        self.static_eye = eye if eye and not rec.count('camera') else None

    def __call__(self, t, stream, item, stack):
        fm, rec = self.fm, self.rec
        self.last_t = t
        if stream == 'odom':
            fm.on_odom(item['pose'])
            if stack.ekf.ready and stack.state_stamp is not None and \
                    stack.state_stamp != self.state_stamp:
                self.state_stamp = stack.state_stamp
                fm.on_state(stack.state_stamp, stack.pose)
        elif stream == 'scan':
            increment = rec.scan_angle_increment or math.tau / len(item['ranges'])
            fm.on_scan(float(item['stamp']), item['ranges'], rec.scan_angle_min, increment,
                       rec.scan_range_min, rec.scan_range_max)
        elif stream == 'fix':
            fm.on_fix(t, item['pose'])
        elif stream == 'grid':
            fm.on_grid(item['data'], rec.grid_resolution, rec.grid_origin)
        elif stream == 'camera':
            fm.on_camera(t, *item['pose'])
        elif stream == 'truth':
            fm.on_truth(item['pose'])
        if stack.points is not self.points:
            self.points = stack.points
            fm.on_plan(stack.points)
        fm.on_goal(stack.goal)
        if self.video_path and (self.next_frame is None or t >= self.next_frame):
            self.next_frame = t if self.next_frame is None else self.next_frame
            while self.next_frame <= t:
                self.next_frame += FRAME_PERIOD
            self.frame(t)

    def render(self, t):
        eye = self.static_eye
        if eye:
            self.fm.on_camera(t, eye['x'], eye['y'], eye.get('axis'))
        return self.fm.render(t)

    def frame(self, t):
        image = self.render(t)
        if self.writer is None:
            h, w = image.shape[:2]
            self.writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS,
                                          (w + w % 2, h + h % 2))
            if not self.writer.isOpened():
                raise OSError(f'cannot write a video to {self.video_path}')
        h, w = image.shape[:2]
        self.writer.write(cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE))
        self.frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()


def draw(rec, out, video=None, margin=1.5, laser=(0., 0., 0.)):
    """Returns (final picture, summary dict). Writes `out`, and `video` if given."""
    meta = rec.meta
    eye = meta.get('eye') or {}
    fm = FieldMap(arena_of(rec), rec.grid_resolution, margin, laser,
                  view_width_deg=math.degrees(eye['hfov']) if eye.get('hfov') else 75.0,
                  robot_radius=meta.get('robot_radius', 0.105), scene_boxes=meta.get('boxes', []))
    painter = Painter(fm, rec, video)
    extra = tuple(s for s in ('camera', 'truth') if rec.count(s))
    try:
        replay(rec, laser=laser, robot_radius=fm.robot_radius, observer=painter,
               extra_streams=extra)
        image = painter.render(painter.last_t)
        if video:
            painter.frame(painter.last_t)
    finally:
        painter.close()
    if not write(image, out):
        raise OSError(f'cannot write {out}')
    return image, dict(frames=painter.frames, pose=fm.pose, occupied=int(fm.lidar.occupied().sum()),
                       fm=fm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('recording', nargs='?', help='.npz from run_sim.py --record or '
                        'bag_to_recording.py (or use --scenario)')
    parser.add_argument('--scenario', choices=sorted(SCENARIOS),
                        help='run this simulator scenario and draw it')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True, metavar='FILE', help='PNG of the last frame')
    parser.add_argument('--video', metavar='FILE',
                        help='MP4, a frame every 0.2 s of recording time')
    parser.add_argument('--margin', type=float, default=1.5,
                        help='metres of room around the arena that the LiDAR map covers')
    parser.add_argument('--laser', nargs=3, type=float, default=(0., 0., 0.),
                        metavar=('X', 'Y', 'YAW'),
                        help='laser pose in the base, metres and radians')
    args = parser.parse_args(argv)
    if bool(args.recording) == bool(args.scenario):
        parser.error('give a recording or --scenario, not both and not neither')

    if args.recording:
        rec = Recording.load(args.recording)
    else:
        rec = run_sim.run(args.scenario, seed=args.seed, record=True)['recording']
    image, info = draw(rec, args.out, args.video, args.margin, tuple(args.laser))
    pose = info['pose']
    where = ('no pose' if pose is None else
             f'x={pose[0]:.2f} y={pose[1]:.2f} yaw={math.degrees(pose[2]):.0f} deg')
    print(f"saved {args.out} ({image.shape[1]}x{image.shape[0]})"
          + (f" and {args.video} ({info['frames']} frames)" if args.video else '')
          + f": final pose {where}, {info['occupied']} LiDAR cells occupied")
    return 0


if __name__ == '__main__':
    sys.exit(main())
