"""Inspect Reach OWLv2 detections on one saved image using a local model."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for package in ('eye_mission', 'eye_estimation'):
    sys.path.insert(0, str(ROOT / 'src' / package))

from eye_mission.command_parser import open_target
from eye_mission.open_vision import (DEFAULT_IMAGE_SIZE, IMAGE_SIZES, Owlv2Predictor, colour_match,
                                    estimate_target, validate_calibration)


def read_calibration(path, image_shape):
    """Load the camera's measured calibration and pose for this exact image."""
    with path.open(encoding='utf-8') as source:
        values = json.load(source)
    if values['image_size'] != [image_shape[1], image_shape[0]]:
        raise ValueError('Calibration image_size must match the image width and height.')
    transform = np.asarray(values['optical_to_world'], dtype=float)
    intrinsics = np.asarray(values['intrinsics'], dtype=float)
    distortion = np.asarray(values['distortion'], dtype=float)
    arena = tuple(values['arena'])
    validate_calibration(transform, intrinsics, distortion, arena)
    return transform, intrinsics, distortion, arena


def annotate(image, detections, path):
    for detection in detections:
        x1, y1, x2, y2 = map(round, detection.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (38, 210, 70), 2)
        cv2.putText(image, f'{detection.score:.2f}', (x1, max(15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (38, 210, 70), 2)
    if not cv2.imwrite(str(path), image):
        raise ValueError(f'Could not write the annotated image: {path}')


def main(argv=None, *, predictor_factory=Owlv2Predictor):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text', required=True, help='an explicit command, e.g. find the black sneaker')
    parser.add_argument('--image', required=True, type=Path, help='a saved image')
    parser.add_argument('--model-dir', required=True, type=Path, help='a local OWLv2 snapshot')
    parser.add_argument('--image-size', type=int, choices=IMAGE_SIZES, default=DEFAULT_IMAGE_SIZE,
                        help='OWLv2 inference resolution (default: %(default)s)')
    parser.add_argument('--calibration', type=Path, help='measured, per-image calibration JSON')
    parser.add_argument('--annotate', type=Path, help='optional output image with raw boxes and scores')
    args = parser.parse_args(argv)
    phrase = open_target(args.text)
    if phrase is None:
        parser.error('Ask to find one object with a short description, e.g. find the black sneaker.')
    if args.annotate and args.annotate.resolve() == args.image.resolve():
        parser.error('--annotate requires a different path from the input image.')
    try:
        image = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Could not read the image: {args.image}')
        calibration = read_calibration(args.calibration, image.shape) if args.calibration else None
        detections = sorted(predictor_factory(args.model_dir, args.image_size)(image, phrase),
                            key=lambda d: -d.score)
        result = {'target': phrase, 'image_size': [image.shape[1], image.shape[0]],
                  'detections': [{'xyxy': detection.box, 'score': detection.score,
                                  'colour_match': colour_match(image, phrase, detection)}
                                 for detection in detections]}
        exit_code = 0
        if calibration is not None:
            transform, k, distortion, arena = calibration
            estimate = estimate_target(detections, image, transform, k, distortion, arena=arena,
                                       phrase=phrase)
            result.update(status=estimate.status, contact_xy_m=estimate.contact)
            exit_code = int(estimate.contact is None)
        if args.annotate:
            annotate(image, detections, args.annotate)
    except (cv2.error, ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
