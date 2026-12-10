"""What the simulator says is in the arena, as the JSON on /eye/objects. Pure Python, no ROS.

On the real robot YOLO produces this list. The simulator has no images, so it
reads the objects straight from the world.
"""
CONFIDENCE = 0.9


def objects_message(boxes, stamp):
    """The /eye/objects dict for `boxes` (an iterable of world.Box) at time `stamp` (s).

    Every obstacle in the world is listed at its true current position, whether
    or not the camera could see it this frame: the simulator does not track
    per-object visibility. Unlabelled boxes are called 'box'. `radius` is half the
    larger footprint side.
    """
    return {
        'stamp': round(float(stamp), 3),
        'frame': 'world',
        'objects': [{
            'label': box.label or 'box',
            'confidence': CONFIDENCE,
            'x': round(float(box.cx), 3),
            'y': round(float(box.cy), 3),
            'z': 0.0,
            'radius': round(max(box.w, box.h) / 2.0, 3),
        } for box in boxes],
    }
