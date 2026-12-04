import numpy as np
import pytest

from eye_mission.open_vision import Detection, isolate

IMAGE = np.zeros((480, 640, 3), np.uint8)
SHOE = Detection((350., 225., 430., 280.), 0.41)
DUPLICATE = Detection((354., 227., 427., 281.), 0.31)
SECOND_SHOE = Detection((455., 215., 513., 273.), 0.17)
WEAK_SECOND = Detection((455., 215., 513., 273.), 0.12)


def test_one_credible_match_is_isolated_and_returned():
    assert isolate([SHOE], IMAGE, 'shoe') == ('isolated', SHOE)


def test_overlapping_boxes_around_one_object_are_still_isolated_with_the_best_score():
    assert isolate([DUPLICATE, SHOE, WEAK_SECOND], IMAGE, 'shoe') == ('isolated', SHOE)


@pytest.mark.parametrize('detections', [
    [], [Detection(SHOE.box, 0.19)], [Detection((350., 280., 430., 225.), 0.9)],
    [Detection(SHOE.box, float('nan'))],
])
def test_weak_or_invalid_detections_are_low_confidence(detections):
    assert isolate(detections, IMAGE, 'shoe') == ('low_confidence', None)


def test_a_different_object_with_a_credible_score_is_ambiguous():
    assert isolate([SHOE, SECOND_SHOE], IMAGE, 'shoe') == ('ambiguous', None)


def test_wrong_colour_is_a_mismatch_and_right_colour_isolates():
    image = IMAGE.copy()
    image[225:280, 350:430] = (255, 0, 0)
    assert isolate([SHOE], image, 'red shoe') == ('colour_mismatch', None)
    assert isolate([SHOE], image, 'blue shoe') == ('isolated', SHOE)


def test_colour_filter_removes_the_rival_before_ambiguity_is_judged():
    image = IMAGE.copy()
    image[225:280, 350:430] = (255, 0, 0)
    assert isolate([SHOE, SECOND_SHOE], image, 'blue shoe') == ('isolated', SHOE)
