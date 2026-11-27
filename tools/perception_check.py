"""Run perception on saved camera frames, no ROS: the hardware checks for B1 and B2.

    # B1: a tag taped at 2.000 m from the lens. Is the measured range within 2 %?
    python tools/perception_check.py frames/ --tag 10 --expect-range 2.0

    # B2: robot parked on a taped checkpoint. Are the fixes within ~5 cm?
    python tools/perception_check.py frames/ --expect-pose 1.20 0.80 1.57 --annotate out/

    python tools/perception_check.py frame_0001.jpg --annotate out/     # one picture

Frames come from reachy_bridge/view_camera.py --record (or --save-dir), named
frame_<unix seconds>.jpg, so the stamps are real. Other names get one stamp per
`--fps`. Uses src/eye_perception/config/camera.yaml and tags.yaml unless told otherwise:
until B1 is done, camera.yaml is a placeholder and ranges are only approximate.

--annotate draws every tag (outline, id, axes, range) plus the pose and fix.
--csv writes one row per frame.
"""
import argparse
import csv
import glob
import math
import os
import re
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'eye_perception'))

from eye_perception.camera_info import load_camera_yaml  # noqa: E402
from eye_perception.overlay import draw, tag_ranges  # noqa: E402
from eye_perception.tag_localizer import camera_body, planar_pose  # noqa: E402
from eye_perception.tag_pipeline import TagPipeline, load_tags  # noqa: E402

CONFIG = os.path.join(ROOT, 'src', 'eye_perception', 'config')
STAMP = re.compile(r'(\d+(?:\.\d+)?)')


def frame_paths(target):
    if os.path.isfile(target):
        return [target]
    return sorted(p for ext in ('jpg', 'jpeg', 'png', 'bmp') for p in glob.glob(os.path.join(target, f'*.{ext}')))


def stamp_of(path, index, fps):
    """frame_<seconds>.jpg -> seconds; anything else -> index / fps."""
    m = STAMP.fullmatch(os.path.splitext(os.path.basename(path))[0][len('frame_'):])
    if os.path.basename(path).startswith('frame_') and m:
        return float(m.group(1))
    return index / fps


def run(paths, camera_yaml, tags_yaml, fps=4.0, annotate=None):
    """One dict per frame: name, stamp, ids, ranges {id: m}, camera (x, y, z, view yaw) or None,
    fix (tag_id, x, y, yaw, sigma_x, sigma_y, sigma_yaw) or None, stale (bool)."""
    cam = load_camera_yaml(camera_yaml)
    cfg, robot_tags, anchor_tags, _ = load_tags(tags_yaml)
    pipe = TagPipeline(cfg, robot_tags, anchor_tags)
    sizes = {i: float(cfg['robot_tag_size']) for i in robot_tags}
    sizes.update({i: float(cfg['anchor_tag_size']) for i in anchor_tags})
    if annotate:
        os.makedirs(annotate, exist_ok=True)

    rows = []
    for n, path in enumerate(paths):
        image = cv2.imread(path)
        if image is None:
            print(f'{path}: not an image, skipped')
            continue
        h, w = image.shape[:2]
        if (w, h) != (cam['width'], cam['height']):
            raise SystemExit(f'{path} is {w}x{h} but camera.yaml is for {cam["width"]}x{cam["height"]}')
        stamp = stamp_of(path, n, fps)
        result = pipe.process(image, stamp, cam['K'], cam['dist'])
        found = pipe.detector.detect(image)
        ranges = {i: r for i, (r, _) in tag_ranges(found, sizes, cam['K'], cam['dist']).items()}
        row = dict(name=os.path.basename(path), stamp=stamp, ids=sorted(found), ranges=ranges,
                   camera=None, fix=None, stale=result.stale_camera)
        if result.camera is not None:
            body = camera_body(result.camera)
            row['camera'] = (*body[:3, 3], planar_pose(body)[2])
        if result.fix is not None:
            f = result.fix
            row['fix'] = (f.tag_id, *f.pose, *np.sqrt(np.diag(f.cov)))
        rows.append(row)

        if annotate:
            lines = [row['name']]
            if row['camera']:
                x, y, z, yaw = row['camera']
                lines.append(f'camera  x {x:.3f}  y {y:.3f}  z {z:.3f}  view {math.degrees(yaw):.1f} deg')
            if row['fix']:
                t, x, y, yaw = row['fix'][:4]
                lines.append(f'robot (tag {t})  x {x:.3f}  y {y:.3f}  yaw {math.degrees(yaw):.1f} deg')
            elif row['stale']:
                lines.append('robot tags seen, no recent camera pose (no anchor in view)')
            cv2.imwrite(os.path.join(annotate, row['name']),
                        draw(image, found, sizes, cam['K'], cam['dist'], lines))
    return rows


def summarize(rows, tag=None, expect_range=None, expect_pose=None):
    """Printable summary lines, plus a dict of the numbers the checks use."""
    out, stats = [], {}
    n_cam = sum(r['camera'] is not None for r in rows)
    fixes = np.array([r['fix'][1:4] for r in rows if r['fix']]) if any(r['fix'] for r in rows) else None
    out.append(f'{len(rows)} frames: camera pose in {n_cam}, robot fix in {0 if fixes is None else len(fixes)}')

    if tag is not None:
        rs = np.array([r['ranges'][tag] for r in rows if tag in r['ranges']])
        if len(rs) == 0:
            out.append(f'tag {tag}: never seen (or its size is not in tags.yaml)')
        else:
            med = float(np.median(rs))
            stats['range_median'] = med
            line = f'tag {tag}: range median {med:.3f} m, spread {rs.std():.4f} m over {len(rs)} frames'
            if expect_range:
                err = 100.0 * (med - expect_range) / expect_range
                stats['range_error_pct'] = err
                line += f'; tape {expect_range:.3f} m -> {err:+.2f} % ({"PASS" if abs(err) <= 2.0 else "FAIL"}, B1 needs 2 %)'
            out.append(line)

    if fixes is not None:
        mean = fixes.mean(axis=0)
        mean[2] = math.atan2(np.sin(fixes[:, 2]).mean(), np.cos(fixes[:, 2]).mean())
        stats['fix_mean'] = mean
        out.append(f'fix mean x {mean[0]:.3f}  y {mean[1]:.3f}  yaw {math.degrees(mean[2]):.1f} deg; '
                   f'spread {fixes[:, 0].std():.3f} / {fixes[:, 1].std():.3f} m')
        if expect_pose is not None:
            e = np.hypot(*(fixes[:, :2] - np.asarray(expect_pose[:2])).T)
            dyaw = np.degrees(np.abs([math.remainder(a - expect_pose[2], 2 * math.pi) for a in fixes[:, 2]]))
            stats['fix_err_median'] = float(np.median(e))
            stats['fix_err_max'] = float(e.max())
            out.append(f'fix error vs checkpoint: median {np.median(e) * 100:.1f} cm, max {e.max() * 100:.1f} cm, '
                       f'yaw median {np.median(dyaw):.1f} deg '
                       f'({"PASS" if np.median(e) <= 0.05 else "FAIL"}, B2 aims for about 5 cm)')
    return out, stats


def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'stamp', 'ids', 'cam_x', 'cam_y', 'cam_z', 'cam_view_yaw',
                    'fix_tag', 'fix_x', 'fix_y', 'fix_yaw', 'sigma_x', 'sigma_y', 'sigma_yaw', 'ranges'])
        for r in rows:
            cam = r['camera'] or ('',) * 4
            fix = r['fix'] or ('',) * 7
            w.writerow([r['name'], f'{r["stamp"]:.3f}', ' '.join(map(str, r['ids'])), *cam, *fix,
                        ' '.join(f'{i}:{v:.4f}' for i, v in sorted(r['ranges'].items()))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('frames', help='a folder of frames, or one image')
    ap.add_argument('--camera', default=os.path.join(CONFIG, 'camera.yaml'))
    ap.add_argument('--tags', default=os.path.join(CONFIG, 'tags.yaml'))
    ap.add_argument('--fps', type=float, default=4.0, help='for frames without a stamp in the name')
    ap.add_argument('--tag', type=int, help='report this tag\'s range (B1 taped-distance check)')
    ap.add_argument('--expect-range', type=float, help='taped distance to --tag, in metres')
    ap.add_argument('--expect-pose', type=float, nargs=3, metavar=('X', 'Y', 'YAW'),
                    help='the robot\'s checkpoint in W (m, m, rad), for B2')
    ap.add_argument('--annotate', help='write annotated frames to this folder')
    ap.add_argument('--csv', help='write one row per frame to this file')
    args = ap.parse_args(argv)
    if args.expect_range and args.tag is None:
        ap.error('--expect-range needs --tag')

    paths = frame_paths(args.frames)
    if not paths:
        raise SystemExit(f'no frames in {args.frames}')
    rows = run(paths, args.camera, args.tags, args.fps, args.annotate)
    for r in rows:
        bits = [f'{r["name"]}: tags {r["ids"] or "-"}']
        if r['camera']:
            bits.append('camera ({:.3f}, {:.3f}, {:.3f})'.format(*r['camera'][:3]))
        if r['fix']:
            bits.append('fix tag {} ({:.3f}, {:.3f}, {:.1f} deg)'.format(
                r['fix'][0], r['fix'][1], r['fix'][2], math.degrees(r['fix'][3])))
        elif r['stale']:
            bits.append('robot seen, camera pose stale')
        print('  '.join(bits))
    lines, stats = summarize(rows, args.tag, args.expect_range, args.expect_pose)
    print()
    print('\n'.join(lines))
    if args.csv:
        write_csv(rows, args.csv)
        print(f'wrote {args.csv}')
    if args.annotate:
        print(f'annotated frames in {args.annotate}/')
    return rows, stats


if __name__ == '__main__':
    main()
