"""Camera calibration from checkerboard pictures: board images in, camera.yaml out (B1).

    python tools/make_checkerboard.py                          # print it at 100 %, measure a square
    python tools/calibrate_camera.py captures/board --cols 8 --rows 6 --square 0.025
    python tools/calibrate_camera.py captures/board --cols 8 --rows 6 --square 0.025 \
        --out /tmp/camera.yaml --debug-dir /tmp/calib          # corner pictures to check by eye

--cols and --rows count INNER corners, not squares (a 9 x 7 board has 8 x 6).
--square is one square's side in metres, as measured on the print.

Writes src/eye_perception/config/camera.yaml by default, in the ROS camera-info
format, with the date, resolution, RMS and board in a comment. Lock the focus
first, and take 20-40 pictures at the resolution the bridge streams, reaching
every edge and corner of the image, some tilted 30-45 degrees.

Adapted from our EECS 106A Lab 6 solution (reconstruction/calibrate.py).
"""
import argparse
import datetime
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'eye_perception'))

from eye_perception.camera_info import write_camera_yaml  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, 'src', 'eye_perception', 'config', 'camera.yaml')
SUBPIX_WINDOW = (11, 11)
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
RMS_TARGET = 1.0          # px; B1's bar


def board_points(cols, rows, square):
    """(cols*rows, 3) corner positions on the board's z = 0 plane, row by row, left to right."""
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return points


def find_corners(gray, cols, rows):
    """(cols*rows, 2) refined corner pixels, or None if the whole board isn't found."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags=flags)
    if not found or corners is None:
        return None
    corners = cv2.cornerSubPix(gray, corners, SUBPIX_WINDOW, (-1, -1), SUBPIX_CRITERIA)
    return corners.reshape(-1, 2)


def calibrate(images, cols, rows, square, names=None):
    """Calibrate from a list of BGR or grey images. Returns a dict:

    K, dist (k1, k2, p1, p2, k3), rms (px), image_size (w, h), used (names of images where the
    board was found), skipped (names where it wasn't), per_image_rms (px, one per used image).
    """
    names = names or [f'image {i}' for i in range(len(images))]
    grid = board_points(cols, rows, square)
    object_points, image_points, used, skipped = [], [], [], []
    size = None
    for name, image in zip(names, images):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        this = (gray.shape[1], gray.shape[0])
        if size is None:
            size = this
        elif this != size:
            raise ValueError(f'{name} is {this[0]}x{this[1]}, the others are {size[0]}x{size[1]}: '
                             'calibrate one resolution at a time')
        corners = find_corners(gray, cols, rows)
        if corners is None:
            skipped.append(name)
            continue
        object_points.append(grid)
        image_points.append(corners.astype(np.float32))
        used.append(name)
    if len(used) < 5:
        raise ValueError(f'found the board in only {len(used)} images; need at least 5 (20-40 is better)')

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, [p.reshape(-1, 1, 2) for p in image_points], size, None, None)
    per_image = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        per_image.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1)))))
    return dict(K=K, dist=dist.ravel(), rms=float(rms), image_size=size, used=used, skipped=skipped,
                per_image_rms=per_image, image_points=image_points)


def comments(result, cols, rows, square, when=None):
    w, h = result['image_size']
    K = result['K']
    hfov = np.degrees(2 * np.arctan2(w / 2.0, K[0, 0]))
    vfov = np.degrees(2 * np.arctan2(h / 2.0, K[1, 1]))
    when = when or datetime.date.today().isoformat()
    return [f'Calibrated {when} at {w}x{h} with tools/calibrate_camera.py (B1).',
            f'RMS reprojection error {result["rms"]:.3f} px over {len(result["used"])} images; '
            f'board {cols}x{rows} inner corners, {square * 1000:g} mm squares.',
            f'fx {K[0, 0]:.1f} px, fy {K[1, 1]:.1f} px; field of view {hfov:.1f} x {vfov:.1f} deg.']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('image_dir')
    ap.add_argument('--cols', type=int, required=True, help='inner corners across')
    ap.add_argument('--rows', type=int, required=True, help='inner corners down')
    ap.add_argument('--square', type=float, required=True, help='square side in metres')
    ap.add_argument('--out', default=DEFAULT_OUT, help='camera.yaml to write (default: %(default)s)')
    ap.add_argument('--camera-name', default='reachy_mini')
    ap.add_argument('--debug-dir', help='save each image with its detected corners drawn here')
    args = ap.parse_args(argv)

    paths = sorted(p for ext in ('png', 'jpg', 'jpeg', 'bmp')
                   for p in glob.glob(os.path.join(args.image_dir, f'*.{ext}')))
    if not paths:
        raise SystemExit(f'no images in {args.image_dir}')
    images, names = [], []
    for p in paths:
        image = cv2.imread(p)
        if image is None:
            print(f'{os.path.basename(p)}: could not read it, skipped')
            continue
        images.append(image)
        names.append(os.path.basename(p))
    try:
        result = calibrate(images, args.cols, args.rows, args.square, names)
    except ValueError as e:
        raise SystemExit(str(e))

    print(f'found the board in {len(result["used"])}/{len(images)} images')
    for name in result['skipped']:
        print(f'  {name}: no board found, skipped')
    print('\nRMS error per image (px):')
    for name, e in zip(result['used'], result['per_image_rms']):
        print(f'  {name}: {e:.3f}' + ('  <-- check this one' if e > RMS_TARGET else ''))
    np.set_printoptions(precision=3, suppress=True)
    note = comments(result, args.cols, args.rows, args.square)
    print(f'\nRMS reprojection error: {result["rms"]:.3f} px '
          f'({"meets" if result["rms"] <= RMS_TARGET else "MISSES"} the {RMS_TARGET} px target)')
    print(f'K =\n{result["K"]}')
    print(f'dist (k1, k2, p1, p2, k3) = {result["dist"]}')
    print(note[2])

    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
        for name, pts in zip(result['used'], result['image_points']):
            image = images[names.index(name)].copy()
            cv2.drawChessboardCorners(image, (args.cols, args.rows), pts.reshape(-1, 1, 2), True)
            cv2.imwrite(os.path.join(args.debug_dir, name), image)
        print(f'corner pictures in {args.debug_dir}/')

    w, h = result['image_size']
    write_camera_yaml(args.out, result['K'], result['dist'], w, h, args.camera_name, note)
    print(f'saved {args.out}')
    return result


if __name__ == '__main__':
    main()
