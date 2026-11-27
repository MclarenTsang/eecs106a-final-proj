"""Print-ready ArUco tag sheets from tags.yaml (A4, issue #5).

    python tools/make_tags.py                              # every tag, on US Letter, into tags/
    python tools/make_tags.py --ids 10 11 --paper a4 --out sheets
    python tools/make_tags.py --ids 12 --size-mm 150       # one-off size

Writes one 300 dpi PNG per tag id (robot tags, anchors and box tags), each at its group's
size from tags.yaml. That size is the side of the black square, the whole marker including
its black border, which is what the pose solver uses. Under each tag: id, group, dictionary
and size, then a 100 mm ruler.

Print at 100 % ("actual size", not "fit to page") and hold a ruler to the printed one first:
if it is not 100 mm long, the print scale is wrong. Then measure the black square itself, and
put that number in tags.yaml. A tag too big for the page is written anyway on a bigger canvas:
take it to a print shop.
"""
import argparse
import math
import os
import struct
import sys
import zlib

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'eye_perception'))

from eye_perception.tag_detector import get_dictionary  # noqa: E402
from eye_perception.tag_pipeline import load_tags  # noqa: E402

DEFAULT_TAGS = os.path.join(ROOT, 'src', 'eye_perception', 'config', 'tags.yaml')
DPI = 300
PAPER_MM = {'letter': (215.9, 279.4), 'a4': (210.0, 297.0)}     # width, height
FOOTER_MM = 36.0          # text and ruler, below the quiet zone
RULER_MM = 100.0
TICK_PX = 3               # ruler line and end-tick thickness


def mm_px(mm):
    return int(round(mm / 25.4 * DPI))


def marker(dictionary, tag_id, side_px):
    """uint8 image of the whole marker, black border included, side_px on a side."""
    cells = dictionary.markerSize + 2
    if hasattr(cv2.aruco, 'generateImageMarker'):                # OpenCV >= 4.7
        small = cv2.aruco.generateImageMarker(dictionary, tag_id, cells, borderBits=1)
    else:
        small = cv2.aruco.drawMarker(dictionary, tag_id, cells, borderBits=1)
    # One pixel per cell, blown up with no smoothing so every cell edge stays sharp.
    return cv2.resize(small, (side_px, side_px), interpolation=cv2.INTER_NEAREST)


def canvas_size(size_mm, cells, paper):
    """(width_px, height_px, fits). The page, or bigger if the tag, quiet zone and footer
    do not fit on it. The tag is centred, so the footer's room is reserved above it too."""
    side = mm_px(size_mm)
    quiet = math.ceil(side / cells)                 # one marker cell of white all round
    need_w = side + 2 * quiet
    need_h = side + 2 * quiet + 2 * mm_px(FOOTER_MM)
    page_w, page_h = (mm_px(v) for v in PAPER_MM[paper])
    return max(page_w, need_w), max(page_h, need_h), need_w <= page_w and need_h <= page_h


def put_centred(img, text, x_mid, y, scale):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, (x_mid - w // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 2, cv2.LINE_AA)


def sheet(dictionary_name, tag_id, group, size_mm, paper):
    """(page image, fits). The tag centred, the label and the ruler below its quiet zone."""
    dictionary = get_dictionary(dictionary_name)
    cells = dictionary.markerSize + 2
    width, height, fits = canvas_size(size_mm, cells, paper)
    img = np.full((height, width), 255, np.uint8)
    side = mm_px(size_mm)
    x0, y0 = (width - side) // 2, (height - side) // 2
    img[y0:y0 + side, x0:x0 + side] = marker(dictionary, tag_id, side)

    top = y0 + side + math.ceil(side / cells)                   # bottom of the quiet zone
    put_centred(img, f'id {tag_id}  {group}', width // 2, top + mm_px(8), 1.8)
    put_centred(img, f'{dictionary_name}   black square {size_mm:g} mm', width // 2,
                top + mm_px(15), 1.3)
    put_centred(img, f'{RULER_MM:g} mm: check this with a ruler', width // 2, top + mm_px(24), 1.0)
    # The ruler is RULER_MM from the outer edge of one end tick to the outer edge of the other.
    length, rx = mm_px(RULER_MM), (width - mm_px(RULER_MM)) // 2
    ry = top + mm_px(26)
    tick = mm_px(5)
    img[ry + tick // 2: ry + tick // 2 + TICK_PX, rx:rx + length] = 0
    for x in (rx, rx + length - TICK_PX):
        img[ry:ry + tick, x:x + TICK_PX] = 0
    return img, fits


def write_png(path, img):
    """PNG with its 300 dpi in the file, so a print dialog's 100 % really is 100 %."""
    data = bytearray(cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes())
    body = b'pHYs' + struct.pack('>IIB', round(DPI / 0.0254), round(DPI / 0.0254), 1)
    chunk = struct.pack('>I', 9) + body + struct.pack('>I', zlib.crc32(body))
    at = 8 + 4 + 4 + 13 + 4                                     # signature, then the IHDR chunk
    data[at:at] = chunk
    with open(path, 'wb') as f:
        f.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--tags', default=DEFAULT_TAGS, help='tags.yaml (default: the checked-in one)')
    ap.add_argument('--ids', type=int, nargs='+', help='only these tag ids')
    ap.add_argument('--size-mm', type=float, help='black-square side, overriding tags.yaml')
    ap.add_argument('--paper', choices=sorted(PAPER_MM), default='letter')
    ap.add_argument('--out', default='tags', help='folder for the PNGs (default: tags/)')
    args = ap.parse_args(argv)

    cfg, robot, anchors, boxes = load_tags(args.tags)
    groups = [('robot', robot, 'robot_tag_size'), ('anchor', anchors, 'anchor_tag_size'),
              ('box', boxes, 'box_tag_size')]
    todo = [(i, name, args.size_mm or float(cfg[key]) * 1000.0)
            for name, ids, key in groups for i in sorted(ids)]
    if args.ids:
        known = {i for i, _, _ in todo}
        if set(args.ids) - known:
            ap.error(f'ids not in {args.tags}: {sorted(set(args.ids) - known)}')
        todo = [t for t in todo if t[0] in args.ids]

    os.makedirs(args.out, exist_ok=True)
    for tag_id, group, size_mm in todo:
        size_mm = round(size_mm, 3)
        img, fits = sheet(cfg['dictionary'], tag_id, group, size_mm, args.paper)
        path = os.path.join(args.out, f'tag_{tag_id:02d}_{group}.png')
        write_png(path, img)
        h, w = img.shape
        print(f'{path}: {w} x {h} px ({w / DPI * 25.4:.0f} x {h / DPI * 25.4:.0f} mm), '
              f'{group} tag {tag_id}, black square {size_mm:g} mm')
        if not fits:
            print(f'  note: {size_mm:g} mm does not fit on {args.paper} with its quiet zone; '
                  f'written at full size on a bigger canvas. It needs a larger sheet or a print shop.')
    print(f'{len(todo)} sheets in {os.path.abspath(args.out)}. Print at 100 % and check the ruler.')


if __name__ == '__main__':
    main()
