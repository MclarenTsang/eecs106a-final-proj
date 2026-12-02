import cv2
import numpy as np
import pytest

from eye_mission.command_parser import parse
from eye_mission.scan import target_range
from eye_mission.target_detector import TARGETS, locate, spoken_target


K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
# Camera at (1.5, 1.0, 1.2) looking directly down, with image y opposite world y.
CAMERA = np.diag([1., -1., -1., 1.])
CAMERA[:3, 3] = (1.5, 1.0, 1.2)


def test_parsed_target_is_found_at_its_world_position():
    image = np.full((480, 640, 3), 130, np.uint8)
    cv2.circle(image, (400, 290), 17, (0, 0, 255), -1)
    cv2.rectangle(image, (160, 150), (190, 180), (0, 0, 255), -1)
    name = parse('Find the red sphere, please.', TARGETS)
    expected = (1.5 + 80 / 500 * 1.16, 1.0 - 50 / 500 * 1.16)
    assert locate(image, name, CAMERA, K) == pytest.approx(expected, abs=0.02)
    assert locate(image, 'blue ball', CAMERA, K) is None
    assert locate(np.zeros_like(image), name, CAMERA, K) is None


def test_two_matching_objects_are_ambiguous():
    image = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(image, (410, 290), 17, (255, 0, 0), -1)
    cv2.circle(image, (250, 230), 17, (255, 0, 0), -1)
    assert locate(image, 'blue ball', CAMERA, K) is None


@pytest.mark.parametrize('text', ['the red ball', "don't find the blue box",
                                  'find the red ball or the blue box', 'find no target'])
def test_commands_require_one_explicit_nonnegated_request(text):
    assert spoken_target(text) is None


def test_lidar_confirmation_uses_target_bearing_and_filters_invalid_ranges():
    ranges = np.full(360, np.inf)
    ranges[359], ranges[0], ranges[1], ranges[90] = 0.26, np.nan, 3.5, 0.13
    assert target_range(ranges, 0, np.pi / 180, 0.12, 3.5,
                        (0, 0, 0), (1, 0)) == pytest.approx(0.26)
    assert target_range(ranges, 0, np.pi / 180, 0.12, 3.5,
                        (0, 0, 0), (-1, 0)) is None
