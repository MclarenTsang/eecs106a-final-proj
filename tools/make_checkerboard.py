"""A checkerboard to print for tools/calibrate_camera.py (B1).

    python tools/make_checkerboard.py                              # 9 x 7 squares, 25 mm each
    python tools/make_checkerboard.py --squares 10 8 --size-mm 30 --out board.png

Print at 100 % ("actual size", not "fit to page"), tape it flat to something rigid,
and measure a square with a ruler: use that number for --square. A 9 x 7 board has
8 x 6 inner corners, so --cols 8 --rows 6.

Adapted from our EECS 106A Lab 6 solution (reconstruction/make_checkerboard.py).
"""
import argparse

import numpy as np

DPI = 300


def board(squares_across, squares_down, square_px):
    """uint8 board image with a white margin of half a square (the outer corners need it)."""
    margin = square_px // 2
    img = np.full((squares_down * square_px + 2 * margin, squares_across * square_px + 2 * margin),
                  255, np.uint8)
    for r in range(squares_down):
        for c in range(squares_across):
            if (r + c) % 2 == 0:
                img[margin + r * square_px: margin + (r + 1) * square_px,
                    margin + c * square_px: margin + (c + 1) * square_px] = 0
    return img


def main(argv=None):
    import cv2

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--squares', type=int, nargs=2, default=(9, 7), metavar=('ACROSS', 'DOWN'))
    ap.add_argument('--size-mm', type=float, default=25.0)
    ap.add_argument('--out', default='checkerboard.png')
    args = ap.parse_args(argv)
    nx, ny = args.squares
    img = board(nx, ny, int(round(args.size_mm / 25.4 * DPI)))
    cv2.imwrite(args.out, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    w_mm, h_mm = img.shape[1] / DPI * 25.4, img.shape[0] / DPI * 25.4
    print(f'saved {args.out} ({w_mm:.0f} x {h_mm:.0f} mm at {DPI} dpi). '
          f'Then: calibrate_camera.py --cols {nx - 1} --rows {ny - 1} --square {args.size_mm / 1000:g}')


if __name__ == '__main__':
    main()
