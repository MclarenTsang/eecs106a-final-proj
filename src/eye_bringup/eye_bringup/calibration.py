"""Calibration inputs required for a hardware launch."""
from pathlib import Path


def validate_paths(host, tags_file, camera_file):
    required = [('tags_file', tags_file, 'measured tag layout')]
    if host.strip():
        required.append(('camera_file', camera_file, 'measured camera intrinsics'))
    for name, path, purpose in required:
        if not path.strip():
            raise ValueError(f'{name} is required: provide a path to the {purpose}')
        if not Path(path).is_file():
            raise ValueError(f'{name} is not an existing file: {path}')
