"""Draw what the detector saw onto an image: outline, id, axes and range of every tag.

Used by reachy_bridge/view_camera.py --check (live) and tools/perception_check.py
(offline) to check perception by eye, and for B1's taped-distance test: the range
printed next to a tag should match the tape to within 2 %.
"""
import cv2
import numpy as np

from eye_perception.tag_detector import tag_pose

GREEN, ORANGE, WHITE = (60, 200, 60), (0, 160, 255), (255, 255, 255)


def tag_ranges(found, sizes, K, dist=None):
    """{id: (range_m, T_cam_tag)} for every detected tag whose size is known.

    range is the straight-line distance from the camera to the tag centre (what a tape
    from the lens to the tag measures). Tags not in `sizes` are left out.
    """
    out = {}
    for i, corners in found.items():
        if i not in sizes:
            continue
        T = tag_pose(corners, sizes[i], K, dist)
        if T is not None:
            out[i] = (float(np.linalg.norm(T[:3, 3])), T)
    return out


def _text(image, text, org, scale=0.55):
    """White text on a dark box, readable on any background."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(image, (x - 3, y - h - 4), (x + w + 3, y + base + 1), (40, 40, 40), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)


def draw(image, found, sizes, K, dist=None, lines=()):
    """A copy of `image` with every tag drawn. Known tags (in `sizes`) get axes and their range;
    unknown ones an orange outline. `lines` are printed top-left (status, pose, fix)."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    ranges = tag_ranges(found, sizes, K, dist)
    d = np.zeros(5) if dist is None or len(dist) == 0 else np.asarray(dist, dtype=float)
    for i, corners in found.items():
        known = i in ranges
        pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, GREEN if known else ORANGE, 2, cv2.LINE_AA)
        cv2.circle(out, tuple(int(v) for v in pts[0, 0]), 4, GREEN if known else ORANGE, -1)  # corner 0
        label = f'{i}'
        if known:
            r, T = ranges[i]
            label += f'  {r:.3f} m'
            if hasattr(cv2, 'drawFrameAxes'):
                rvec, _ = cv2.Rodrigues(T[:3, :3])
                cv2.drawFrameAxes(out, np.asarray(K, float), d, rvec, T[:3, 3], 0.5 * sizes[i], 2)
        top = corners[:, 1].min()
        _text(out, label, (int(corners[:, 0].min()), int(max(top - 8, 16))))
    for n, line in enumerate(lines):
        _text(out, line, (10, 24 + 22 * n))
    return out
