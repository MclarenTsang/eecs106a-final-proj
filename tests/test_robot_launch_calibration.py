import pytest

from eye_bringup.calibration import validate_paths


def test_explicit_layout_and_reachy_calibration_required(tmp_path):
    camera = tmp_path / 'camera.yaml'
    tags = tmp_path / 'tags.yaml'
    camera.touch()
    tags.touch()
    with pytest.raises(ValueError, match='tags_file is required'):
        validate_paths('', '', '')
    with pytest.raises(ValueError, match='camera_file is required'):
        validate_paths('reachy', str(tags), '')
    with pytest.raises(ValueError, match='camera_file is not an existing file'):
        validate_paths('reachy', str(tags), str(tmp_path / 'missing'))
    validate_paths('reachy', str(tags), str(camera))
    validate_paths('', str(tags), '')
