"""Run YOLO + OpenCV 3D obstacle localization on saved frames, a webcam, or Reachy's live stream.

Examples (no ROS required):
    # 1. Saved image or folder of frames -> print XYZ + TurtleBot distance, save annotated images:
    python tools/yolo_locate.py frames/ --model yolov8n.pt --annotate out/ --csv obstacles.csv

    # 2. Live Reachy Mini stream (with bridge.py running on Reachy):
    python tools/yolo_locate.py --reachy <robot-ip> --model yolov8n.pt

    # 3. Quick laptop webcam check (using camera height + downward tilt instead of floor tags):
    python tools/yolo_locate.py --webcam 0 --model yolov8n.pt --camera-height 0.50 --camera-pitch 20

How 3D coordinates are computed:
  - If floor anchor tags (10-13 in tags.yaml) are visible, they set the exact world frame W.
  - Otherwise, `--camera-height` and `--camera-pitch` provide the camera's height and tilt above
    the floor (Z = 0), so you can get 3D XYZ immediately even without floor tags.
  - If TurtleBot tags (0-4) are visible (or `--robot-pose X Y YAW` is passed), every obstacle also
    reports its distance, perimeter clearance, and bearing relative to the TurtleBot.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import socket
import sys
import time
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in (os.path.join(ROOT, 'src', 'eye_perception'), os.path.join(ROOT, 'reachy_bridge')):
    if _sub not in sys.path:
        sys.path.insert(0, _sub)

from eye_perception.camera_info import load_camera_yaml  # noqa: E402
from eye_perception.tag_pipeline import TagPipeline, load_tags  # noqa: E402
from eye_perception.yolo_obstacles import (  # noqa: E402
    Obstacle3D,
    YoloDetection,
    YoloDetector,
    camera_from_mount,
    draw_yolo_overlay,
    localize_detections,
)

CONFIG = os.path.join(ROOT, 'src', 'eye_perception', 'config')


def frame_paths(target: str) -> List[str]:
    if os.path.isfile(target):
        return [target]
    return sorted(
        p for ext in ('jpg', 'jpeg', 'png', 'bmp')
        for p in glob.glob(os.path.join(target, f'*.{ext}'))
    )


def scale_intrinsics(K: np.ndarray, calib_size: Tuple[int, int],
                     frame_size: Tuple[int, int]) -> np.ndarray:
    """Scale `K` proportionally when a webcam or scaled stream differs from `camera.yaml` size."""
    cw, ch = calib_size
    fw, fh = frame_size
    if (cw, ch) == (fw, fh) or cw <= 0 or ch <= 0:
        return K
    sx, sy = fw / float(cw), fh / float(ch)
    scaled = np.array(K, dtype=float, copy=True)
    scaled[0, 0] *= sx
    scaled[0, 2] *= sx
    scaled[1, 1] *= sy
    scaled[1, 2] *= sy
    return scaled


class FrameLocalizer:
    """Runs ArUco anchor/robot lookup + YOLO 2D detection + 3D floor-ray localization per frame."""

    def __init__(
        self,
        detector: Callable[[np.ndarray], Sequence[YoloDetection]],
        camera_yaml: str,
        tags_yaml: Optional[str] = None,
        *,
        camera_height: float = 0.75,
        camera_pitch_deg: float = 25.0,
        robot_pose: Optional[Tuple[float, float, float]] = None,
        use_arena_bounds: bool = False,
        arena: Tuple[float, float] = (3.0, 2.0),
        origin_tag: Optional[int] = 0,
        pnp: str = 'opencv',
    ):
        cam = load_camera_yaml(camera_yaml)
        self.K = cam['K']
        self.dist = cam['dist']
        self.calib_size = (cam['width'], cam['height'])
        self.detector = detector
        self.pipeline = None
        if tags_yaml and os.path.isfile(tags_yaml):
            cfg, robot_tags, anchor_tags, _ = load_tags(tags_yaml)
            self.pipeline = TagPipeline(cfg, robot_tags, anchor_tags, solver=pnp)
        self.pnp = pnp
        self.camera_height = float(camera_height)
        self.camera_pitch_deg = float(camera_pitch_deg)
        self.mount_cam = (camera_from_mount(self.camera_height, self.camera_pitch_deg)
                          if self.camera_height > 0.0 else None)
        self.default_robot_pose = robot_pose
        self.arena = arena if use_arena_bounds else None
        # Report positions with this anchor tag's centre as (0, 0), its x axis as +X.
        self.origin_tag = None
        self.T_origin_world = None
        if origin_tag is not None and self.pipeline is not None \
                and int(origin_tag) in self.pipeline.anchor_tags:
            self.origin_tag = int(origin_tag)
            self.T_origin_world = np.linalg.inv(self.pipeline.anchor_tags[self.origin_tag])
        self.origin_seen = False
        self.reachy_xyz: Optional[Tuple[float, float, float]] = None

    def to_origin(self, xyz: Sequence[float]) -> Tuple[float, float, float]:
        """World point -> origin-tag frame (unchanged if no origin tag is configured)."""
        if self.T_origin_world is None:
            return tuple(float(v) for v in xyz[:3])
        p = self.T_origin_world @ np.array([xyz[0], xyz[1], xyz[2] if len(xyz) > 2 else 0.0, 1.0])
        return float(p[0]), float(p[1]), float(p[2])

    def status_line(self) -> str:
        """One-line summary of Reachy's position relative to the origin tag."""
        name = f'tag {self.origin_tag}' if self.origin_tag is not None else 'world'
        seen = 'seen' if self.origin_seen else 'NOT seen'
        if self.reachy_xyz is None:
            return f'[{name} {seen}] Reachy pose unknown (no anchor tag in view)'
        x, y, z = self.to_origin(self.reachy_xyz)
        return (f'[{name} {seen}] {name} = (0.000, 0.000) | Reachy camera at '
                f'({x:+.3f}, {y:+.3f}) m, h={z:.3f} m | Reachy->{name}: '
                f'floor {math.hypot(x, y):.3f} m, straight-line {math.sqrt(x*x + y*y + z*z):.3f} m')

    def adjust_pitch(self, delta_deg: float) -> float:
        """Nudge fallback mount pitch live (e.g. `[` / `]` keys) and rebuild `mount_cam`."""
        self.camera_pitch_deg = float(np.clip(self.camera_pitch_deg + delta_deg, -10.0, 85.0))
        if self.camera_height > 0.0:
            self.mount_cam = camera_from_mount(self.camera_height, self.camera_pitch_deg)
        return self.camera_pitch_deg

    def process(self, image: np.ndarray, stamp: float = 0.0):
        """Return `(obstacles, pose_source, robot_pose, annotated_image)`."""
        h, w = image.shape[:2]
        K = scale_intrinsics(self.K, self.calib_size, (w, h))
        T_world_cam = None
        pose_source = 'none'
        robot_pose = self.default_robot_pose
        ignore_tags = []

        if self.pipeline is not None:
            tag_res = self.pipeline.process(image, stamp, K, self.dist)
            T_world_cam = self.pipeline.camera_pose(stamp)
            if T_world_cam is not None:
                pose_source = 'anchor_tags'
            if tag_res.fix is not None:
                robot_pose = tuple(float(v) for v in tag_res.fix.pose)
            ignore_tags = list(tag_res.corners.values())
            self.origin_seen = self.origin_tag is not None and self.origin_tag in tag_res.corners
        self.reachy_xyz = (tuple(float(v) for v in T_world_cam[:3, 3])
                           if T_world_cam is not None and pose_source == 'anchor_tags' else None)

        if T_world_cam is None and self.mount_cam is not None:
            T_world_cam = self.mount_cam
            pose_source = 'camera_mount'

        detections = self.detector(image)
        obstacles = localize_detections(
            detections, image.shape, K, T_world_cam, dist=self.dist,
            robot_pose=robot_pose, arena=self.arena, ignore_tags=ignore_tags,
        )
        if pose_source == 'camera_mount':
            pose_label = (f'camera_mount (h={self.camera_height:.2f}m, '
                          f'pitch={self.camera_pitch_deg:.1f}deg | [ / ] to tune)')
        elif pose_source == 'anchor_tags' and T_world_cam is not None:
            cx, cy, cz = (float(v) for v in T_world_cam[:3, 3])
            pose_label = f'anchor_tags ({self.pnp} PnP) | Reachy=({cx:.2f}, {cy:.2f}, h={cz:.2f}m)'
        else:
            pose_label = pose_source
        header = [f'pose: {pose_label} | obstacles: {len(obstacles)}']
        if robot_pose is not None:
            header.append(
                f'tbot: ({robot_pose[0]:.2f}, {robot_pose[1]:.2f})m, '
                f'yaw {math.degrees(robot_pose[2]):.0f}deg'
            )
        if self.reachy_xyz is not None and self.origin_tag is not None:
            rx, ry, rz = self.to_origin(self.reachy_xyz)
            header.append(f'tag{self.origin_tag}=(0,0) | Reachy ({rx:+.2f}, {ry:+.2f}) m, '
                          f'{math.hypot(rx, ry):.2f} m from tag{self.origin_tag}')
        if self.origin_tag is not None:
            annotated = draw_yolo_overlay(image, obstacles, header,
                                          xyz_frame=f'tag{self.origin_tag}',
                                          xyz_transform=self.to_origin)
        else:
            annotated = draw_yolo_overlay(image, obstacles, header)
        return obstacles, pose_source, robot_pose, annotated


def format_obstacle_line(prefix: str, obs: Obstacle3D,
                         localizer: Optional['FrameLocalizer'] = None) -> str:
    X, Y, Z = obs.xyz
    Xc, Yc, Zc = obs.cam_xyz
    if localizer is not None and localizer.origin_tag is not None:
        X, Y, Z = localizer.to_origin(obs.xyz)
        frame = f'tag{localizer.origin_tag} XYZ'
    else:
        frame = 'XYZ'
    if localizer is not None and localizer.origin_tag is not None:
        # Compact form: only position from the origin tag and distance from Reachy.
        return (f'{prefix}{obs.label:<12} ({int(round(obs.confidence * 100)):2d}%) | '
                f'tag{localizer.origin_tag} XYZ=({X:+.3f}, {Y:+.3f}, {Z:.3f}) m | '
                f'from Reachy: {obs.reachy_distance_m:.3f} m | '
                f'from tag{localizer.origin_tag}: {math.hypot(X, Y):.3f} m')
    msg = (f'{prefix}{obs.label:<12} ({int(round(obs.confidence * 100)):2d}%) | '
           f'{frame}=({X:+.3f}, {Y:+.3f}, {Z:.3f}) m | '
           f'cam XYZ=({Xc:+.3f}, {Yc:+.3f}, {Zc:.3f}) m | '
           f'from Reachy={obs.reachy_distance_m:.3f} m')
    if obs.distance_m is not None:
        deg = f', {math.degrees(obs.bearing_rad):+.1f} deg' if obs.bearing_rad is not None else ''
        rel = (f', rel XY=({obs.robot_rel_xy[0]:+.3f}, {obs.robot_rel_xy[1]:+.3f}) m'
               if obs.robot_rel_xy is not None else '')
        msg += f' | from TBot={obs.distance_m:.3f} m{deg}{rel}'
    return msg


def write_csv(rows: Sequence[Tuple[str, float, str, Obstacle3D]], path: str):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'frame', 'stamp', 'pose_source', 'label', 'confidence',
            'reachy_distance_m',
            'world_x', 'world_y', 'world_z',
            'contact_x', 'contact_y',
            'cam_x', 'cam_y', 'cam_z',
            'width_m', 'depth_m', 'height_m',
            'tbot_distance_m', 'tbot_clearance_m', 'tbot_bearing_deg',
        ])
        for name, stamp, source, obs in rows:
            bearing_deg = (f'{math.degrees(obs.bearing_rad):.2f}'
                           if obs.bearing_rad is not None else '')
            writer.writerow([
                name, f'{stamp:.3f}', source, obs.label, f'{obs.confidence:.3f}',
                f'{obs.reachy_distance_m:.4f}',
                *(f'{v:.4f}' for v in obs.xyz),
                f'{obs.contact_xyz[0]:.4f}', f'{obs.contact_xyz[1]:.4f}',
                *(f'{v:.4f}' for v in obs.cam_xyz),
                f'{obs.width_m:.4f}', f'{obs.depth_m:.4f}', f'{obs.height_m:.4f}',
                f'{obs.distance_m:.4f}' if obs.distance_m is not None else '',
                f'{obs.clearance_m:.4f}' if obs.clearance_m is not None else '',
                bearing_deg,
            ])


def run_files(localizer: FrameLocalizer, target: str, annotate: Optional[str] = None,
              csv_path: Optional[str] = None):
    paths = frame_paths(target)
    if not paths:
        raise SystemExit(f'no images found in {target}')
    if annotate:
        os.makedirs(annotate, exist_ok=True)
    csv_rows = []
    for idx, path in enumerate(paths):
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            continue
        stamp = idx * 0.25
        obstacles, source, _, vis = localizer.process(image, stamp=stamp)
        name = os.path.basename(path)
        print(f'{name} {localizer.status_line()}')
        if not obstacles:
            print(f'{name} [{source}]: no obstacles detected')
        for obs in obstacles:
            print(format_obstacle_line(f'{name} [{source}] -> ', obs, localizer))
            csv_rows.append((name, stamp, source, obs))
        if annotate:
            cv2.imwrite(os.path.join(annotate, name), vis)
    if csv_path:
        write_csv(csv_rows, csv_path)
        print(f'wrote {len(csv_rows)} detections to {csv_path}')
    return csv_rows


def _open_clean_window(title: str) -> None:
    """Disable OpenCV Qt toolbar/status chrome when available."""
    flags = cv2.WINDOW_NORMAL | getattr(cv2, 'WINDOW_GUI_NORMAL', 0)
    cv2.namedWindow(title, flags)


def _connect_ipv4_first(host: str, port: int, timeout: float = 15.0) -> socket.socket:
    """Prefer IPv4 on macOS so `.local` / LAN names don't fail with IPv6 `Undefined error: 0`."""
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        infos = []
    for family, socktype, proto, _, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        sock.settimeout(timeout)
        try:
            sock.connect(sockaddr)
            return sock
        except OSError:
            sock.close()
    return socket.create_connection((host, port), timeout=timeout)


def _save_snapshot(folder: str, stamp: float, raw: np.ndarray, vis: np.ndarray,
                   source: str, obstacles: Sequence[Obstacle3D],
                   csv_rows: list, csv_path: Optional[str]) -> str:
    os.makedirs(folder, exist_ok=True)
    base = f'snap_{stamp:.3f}'
    vis_path = os.path.join(folder, f'{base}_annotated.png')
    raw_path = os.path.join(folder, f'{base}_raw.jpg')
    cv2.imwrite(vis_path, vis)
    cv2.imwrite(raw_path, raw)
    for obs in obstacles:
        csv_rows.append((f'{base}_raw.jpg', stamp, source, obs))
    out_csv = csv_path or os.path.join(folder, 'snapshots.csv')
    write_csv(csv_rows, out_csv)
    return f'{vis_path} (logged {len(obstacles)} obstacles -> {out_csv})'


def run_reachy(localizer: FrameLocalizer, host: str, annotate: Optional[str] = None,
               csv_path: Optional[str] = None):
    import protocol

    snap_dir = annotate or os.path.join(ROOT, 'runs', 'yolo_snapshots')
    csv_rows: list = []
    win = 'Reachy YOLO 3D Obstacles'
    _open_clean_window(win)
    print(f'Connecting to Reachy bridge at {host}:{protocol.PORT} '
          f'(keys: a/d = pan head left/right, c = center, s = save snapshot, q = quit)...')
    sync = protocol.ClockSync()
    last_sync = last_print = time.time()
    got_first = False
    pan_cmd: Optional[float] = None
    start_pan: float = 0.0
    with _connect_ipv4_first(host, protocol.PORT, timeout=15) as conn:
        conn.settimeout(10)
        print('TCP connected! Waiting for first camera frame (if this hangs >5s, another client is hogging bridge.py)...')
        conn.sendall(protocol.sync_request())
        for _ in range(protocol.FRAMES_IN_FLIGHT):
            conn.sendall(protocol.frame_request())
        while True:
            try:
                header, payload = protocol.receive(conn)
            except socket.timeout:
                raise SystemExit(
                    'Timed out waiting for frames: another client (e.g. an SSH 8106 tunnel / Docker ROS node) '
                    'is already connected to bridge.py! Close that other client and retry.'
                )
            if not got_first and header.get('type') == 'frame':
                got_first = True
                conn.settimeout(60)
                print('First frame received! Look for the Python icon in your Mac Dock if window is behind Terminal.')
            now = time.time()
            if header['type'] == 'sync_rep':
                sync.add(header['t0'], header['t1'], now)
                continue
            if header['type'] != 'frame':
                continue
            conn.sendall(protocol.frame_request())
            if now - last_sync >= 1.0:
                conn.sendall(protocol.sync_request(now))
                last_sync = now
            raw_yaw = header.get('head_yaw')
            if pan_cmd is None and raw_yaw is not None and math.isfinite(float(raw_yaw)):
                pan_cmd = start_pan = float(raw_yaw)
            raw_stamp = float(header.get('stamp', now))
            stamp = sync.to_local(raw_stamp) if sync.ready else raw_stamp
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            obstacles, source, _, vis = localizer.process(frame, stamp=stamp)
            if now - last_print >= 0.5:
                last_print = now
                print(localizer.status_line(), flush=True)
                for obs in obstacles:
                    print('    ' + format_obstacle_line(f'[{source}] ', obs, localizer), flush=True)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key in (ord('a'), ord('d'), ord('c')):
                base_pan = 0.0 if pan_cmd is None else pan_cmd
                if key == ord('a'):
                    pan_cmd = min(math.radians(145.0), base_pan + math.radians(10.0))
                elif key == ord('d'):
                    pan_cmd = max(-math.radians(145.0), base_pan - math.radians(10.0))
                else:
                    pan_cmd = start_pan
                conn.sendall(protocol.pack({'type': 'head_cmd', 'pan': float(pan_cmd)}))
                print(f'head pan -> {math.degrees(pan_cmd):+.1f} deg')
            elif key in (ord('['), ord('-')):
                print(f'camera_pitch -> {localizer.adjust_pitch(-1.0):.1f} deg')
            elif key in (ord(']'), ord('='), ord('+')):
                print(f'camera_pitch -> {localizer.adjust_pitch(+1.0):.1f} deg')
            elif key == ord('s'):
                print('saved:', _save_snapshot(snap_dir, stamp, frame, vis,
                                               source, obstacles, csv_rows, csv_path))
    cv2.destroyAllWindows()


def run_webcam(localizer: FrameLocalizer, index: int, annotate: Optional[str] = None,
               csv_path: Optional[str] = None):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f'cannot open webcam {index}')
    snap_dir = annotate or os.path.join(ROOT, 'runs', 'yolo_snapshots')
    csv_rows: list = []
    win = 'YOLO 3D Obstacles'
    _open_clean_window(win)
    print(f'Opened webcam {index} (keys: s = save snapshot+CSV, q = quit)...')
    last_print = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            now = time.time()
            obstacles, source, _, vis = localizer.process(frame, stamp=now)
            if now - last_print >= 0.5:
                last_print = now
                print(localizer.status_line(), flush=True)
                for obs in obstacles:
                    print('    ' + format_obstacle_line(f'[{source}] ', obs, localizer), flush=True)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key in (ord('['), ord('-')):
                print(f'camera_pitch -> {localizer.adjust_pitch(-1.0):.1f} deg')
            elif key in (ord(']'), ord('='), ord('+')):
                print(f'camera_pitch -> {localizer.adjust_pitch(+1.0):.1f} deg')
            elif key == ord('s'):
                print('saved:', _save_snapshot(snap_dir, now, frame, vis,
                                               source, obstacles, csv_rows, csv_path))
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('frames', nargs='?', help='image file or folder of frames')
    ap.add_argument('--reachy', metavar='HOST', help='connect to Reachy bridge at HOST')
    ap.add_argument('--webcam', type=int, metavar='INDEX', help='use local webcam INDEX (e.g. 0)')
    ap.add_argument('--model', default='yolov8n.pt',
                    help='YOLO .pt (Ultralytics) or .onnx (OpenCV DNN) weights (default: yolov8n.pt)')
    ap.add_argument('--conf', type=float, default=0.35, help='confidence threshold (default: 0.35)')
    ap.add_argument('--classes', default='',
                    help='optional comma-separated class names/ids to keep (e.g. "cup,bottle,chair")')
    ap.add_argument('--ignore-classes', default='',
                    help='optional comma-separated class names/ids to ignore')
    ap.add_argument('--camera', default=os.path.join(CONFIG, 'camera.yaml'),
                    help='path to camera.yaml')
    default_tags = os.path.join(CONFIG, 'tags_course.yaml')
    if not os.path.isfile(default_tags):
        default_tags = os.path.join(CONFIG, 'tags.yaml')
    ap.add_argument('--tags', default=default_tags,
                    help='path to tags YAML (default: tags_course.yaml, provides anchor & TurtleBot tags)')
    ap.add_argument('--camera-height', type=float, default=0.75,
                    help='fallback camera height above floor in metres when no anchor tag is seen')
    ap.add_argument('--camera-pitch', type=float, default=25.0,
                    help='fallback downward camera tilt in degrees when no anchor tag is seen')
    ap.add_argument('--robot-pose', type=float, nargs=3, metavar=('X', 'Y', 'YAW'),
                    help='fallback TurtleBot pose (m, m, rad) when no robot tag is in view')
    ap.add_argument('--clip-arena', action='store_true',
                    help='discard detections outside --arena bounds')
    ap.add_argument('--arena', type=float, nargs=2, default=(3.0, 2.0), metavar=('W', 'H'))
    ap.add_argument('--origin-tag', type=int, default=0,
                    help='anchor tag whose centre is printed as (0, 0) (default: 0; -1 = raw world frame)')
    ap.add_argument('--pnp', choices=('opencv', 'numpy'), default='opencv',
                    help='tag pose solver: OpenCV solvePnP or the numpy planar_pnp (default: opencv)')
    ap.add_argument('--annotate', help='folder to write annotated output images')
    ap.add_argument('--csv', help='write per-obstacle coordinates & distances to CSV')
    args = ap.parse_args(argv)

    sources = sum([bool(args.frames), bool(args.reachy), args.webcam is not None])
    if sources != 1:
        ap.error('choose exactly one input: <frames>, --reachy HOST, or --webcam INDEX')

    detector = YoloDetector(
        args.model,
        conf_threshold=args.conf,
        classes=args.classes or None,
        ignore_classes=args.ignore_classes or None,
    )
    localizer = FrameLocalizer(
        detector,
        args.camera,
        args.tags,
        camera_height=args.camera_height,
        camera_pitch_deg=args.camera_pitch,
        robot_pose=tuple(args.robot_pose) if args.robot_pose else None,
        use_arena_bounds=args.clip_arena,
        arena=tuple(args.arena),
        origin_tag=None if args.origin_tag < 0 else args.origin_tag,
        pnp=args.pnp,
    )
    print(f'tag pose solver: {args.pnp}')
    if args.origin_tag >= 0 and localizer.origin_tag is None:
        print(f'warning: tag {args.origin_tag} is not an anchor in {args.tags}; '
              'printing raw world coordinates')

    if args.frames:
        return run_files(localizer, args.frames, annotate=args.annotate, csv_path=args.csv)
    if args.reachy:
        return run_reachy(localizer, args.reachy, annotate=args.annotate, csv_path=args.csv)
    return run_webcam(localizer, args.webcam, annotate=args.annotate, csv_path=args.csv)


if __name__ == '__main__':
    main()
