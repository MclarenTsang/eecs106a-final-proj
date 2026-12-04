"""The search rules for the operator console, with no robot, model or sockets."""
import math
from types import SimpleNamespace

import pytest

import vision_search as vs
from vision_search import Search

SHOE = SimpleNamespace(box=(100., 50., 200., 150.), score=0.4)
JPEG = (960, 540)


def frame(stamp, mode='scan', moving=False, ros=True, yaw=0.3, pitch=0.1, width=1920, height=1080):
    return {'type': 'frame', 'stamp': stamp, 'head_yaw': yaw, 'head_pitch': pitch, 'mode': mode,
            'moving': moving, 'width': width, 'height': height, 'ros': ros}


def feed(search, header, status='isolated', now=0.0, phrase='blue shoe', jpeg=JPEG):
    return search.result(header, status, SHOE if status == 'isolated' else None, jpeg, phrase, now)


def auto_search(since=100.0, now=0.0):
    search = Search()
    assert search.start('blue shoe', since) == [vs.mode('scan')]
    return search


def holding_search():
    search = auto_search()
    assert feed(search, frame(101.0, moving=True, yaw=0.7, pitch=0.2)) == [
        {'type': 'look', 'pan': 0.7, 'pitch': 0.2}]
    assert search.state == 'holding'
    return search


def manual_search(since=100.0):
    search = Search()
    search.set_style('manual')
    assert search.start('blue shoe', since) == [vs.mode('manual')]
    return search


def test_style_defaults_to_auto_and_start_sends_the_matching_mode():
    assert Search().style == 'auto'
    assert auto_search().state == 'scanning'
    assert manual_search().state == 'steering'


def test_unknown_style_is_refused():
    with pytest.raises(ValueError):
        Search().set_style('turbo')


def test_switching_style_while_idle_sends_nothing():
    search = Search()
    assert search.set_style('manual') == [] and search.style == 'manual'
    assert search.state == 'idle'


def test_switching_style_mid_search_changes_the_bridge_mode_and_restarts_the_count():
    search = auto_search()
    assert search.set_style('manual', 105.0) == [vs.mode('manual')]
    assert search.state == 'steering'
    assert feed(search, frame(104.0, mode='manual')) == []     # older than the switch
    feed(search, frame(106.0, mode='manual'))
    assert search.set_style('auto', 107.0) == [vs.mode('scan')]
    assert search.state == 'scanning' and search._count == 0


def test_first_isolated_result_even_moving_sends_look_to_where_it_was_seen():
    search = auto_search()
    assert feed(search, frame(101.0), 'low_confidence') == []
    assert search.state == 'scanning'
    messages = feed(search, frame(102.0, moving=True, yaw=-0.4, pitch=0.25))
    assert messages == [{'type': 'look', 'pan': -0.4, 'pitch': 0.25}]
    assert search.state == 'holding'


def test_two_still_isolated_frames_after_the_look_lock_on_with_the_newer_frames_box():
    search = holding_search()
    assert feed(search, frame(102.0, mode='manual', moving=True)) == []      # still settling
    assert feed(search, frame(103.0, mode='manual', yaw=0.7)) == []
    messages = feed(search, frame(104.0, mode='manual', yaw=0.7))
    assert messages == [{'type': 'target', 'phrase': 'blue shoe', 'box': [200.0, 100.0, 400.0, 300.0],
                         'score': 0.4, 'stamp': 104.0}]
    assert search.state == 'idle' and not search.active
    assert 'Sent blue shoe' in search.message


def test_box_is_scaled_by_the_headers_size_over_the_jpegs_actual_size():
    search = manual_search()
    feed(search, frame(101.0, mode='manual', width=1280, height=720))
    messages = feed(search, frame(102.0, mode='manual', width=1280, height=720), jpeg=(640, 360))
    assert messages[0]['box'] == [200.0, 100.0, 400.0, 300.0]
    search = manual_search()
    feed(search, frame(101.0, mode='manual', width=1920, height=1080), jpeg=(480, 270))
    messages = feed(search, frame(102.0, mode='manual', width=1920, height=1080), jpeg=(480, 270))
    assert messages[0]['box'] == [400.0, 200.0, 800.0, 600.0]


def test_frames_that_are_not_still_manual_frames_do_not_count_while_holding():
    search = holding_search()
    assert feed(search, frame(102.0, mode='scan')) == []
    assert feed(search, frame(103.0, mode='manual', moving=True)) == []
    assert search._count == 0
    assert feed(search, frame(104.0, mode='manual')) == []
    assert search._count == 1


def test_a_still_frame_that_does_not_isolate_resumes_scanning():
    search = holding_search()
    feed(search, frame(103.0, mode='manual'))
    assert feed(search, frame(104.0, mode='manual'), 'low_confidence') == [vs.mode('scan')]
    assert search.state == 'scanning' and search._count == 0


def test_ambiguous_frame_never_locks_and_the_status_says_so():
    search = auto_search()
    assert feed(search, frame(101.0), 'ambiguous') == []
    assert 'More than one match' in search.message
    search = holding_search()
    feed(search, frame(103.0, mode='manual'))
    assert feed(search, frame(104.0, mode='manual'), 'ambiguous') == [vs.mode('scan')]
    assert 'More than one match' in search.message
    search = manual_search()
    for stamp in (101.0, 102.0, 103.0):
        assert feed(search, frame(stamp, mode='manual'), 'ambiguous') == []
    assert search.state == 'steering' and 'More than one match' in search.message


def test_a_hold_without_a_lock_times_out_and_resumes_scanning():
    search = auto_search()
    feed(search, frame(101.0), now=10.0)
    assert search.tick(10.0 + vs.HOLD_TIMEOUT - 0.1) == []
    assert search.tick(10.0 + vs.HOLD_TIMEOUT) == [vs.mode('scan')]
    assert search.state == 'scanning'
    assert search.tick(30.0) == []


def test_a_late_result_also_triggers_the_timeout_before_it_is_judged():
    search = holding_search()
    messages = feed(search, frame(105.0, mode='manual'), now=vs.HOLD_TIMEOUT + 1)
    assert messages == [vs.mode('scan')] and search.state == 'scanning'


def test_manual_counts_still_isolated_frames_and_a_miss_resets_the_count():
    search = manual_search()
    assert feed(search, frame(101.0, mode='manual')) == []
    assert feed(search, frame(102.0, mode='manual'), 'low_confidence') == []
    assert feed(search, frame(103.0, mode='manual')) == []
    assert search._count == 1
    messages = feed(search, frame(104.0, mode='manual'))
    assert [m['type'] for m in messages] == ['target'] and messages[0]['stamp'] == 104.0


def test_manual_ignores_moving_frames_without_resetting():
    search = manual_search()
    feed(search, frame(101.0, mode='manual'))
    assert feed(search, frame(102.0, mode='manual', moving=True), 'low_confidence') == []
    assert search._count == 1
    assert feed(search, frame(103.0, mode='manual'))[0]['type'] == 'target'


def test_manual_sends_nothing_for_a_candidate_that_has_not_locked():
    search = manual_search()
    assert feed(search, frame(101.0, mode='manual')) == []
    assert search.state == 'steering'


def test_stamps_must_increase():
    search = manual_search()
    feed(search, frame(105.0, mode='manual'))
    assert feed(search, frame(105.0, mode='manual')) == []
    assert feed(search, frame(104.0, mode='manual')) == []
    assert search._count == 1
    assert feed(search, frame(106.0, mode='manual'))[0]['type'] == 'target'


def test_results_older_than_the_search_or_for_another_phrase_are_ignored():
    search = auto_search(since=100.0)
    assert feed(search, frame(100.0)) == []
    assert feed(search, frame(99.0)) == []
    assert feed(search, frame(101.0), phrase='red cup') == []
    assert search.state == 'scanning'
    assert feed(search, frame(101.0))[0]['type'] == 'look'


def test_results_when_idle_are_ignored():
    assert feed(Search(), frame(101.0)) == []


def test_malformed_headers_are_ignored():
    search = manual_search()
    assert feed(search, {'type': 'frame', 'stamp': 101.0}) == []
    assert feed(search, frame(101.0, width=None)) == []
    assert search._count == 0


def test_stop_sends_follow_even_when_idle():
    search = Search()
    assert search.stop() == [vs.mode('follow')]
    search = holding_search()
    assert search.stop() == [vs.mode('follow')]
    assert search.state == 'idle'
    assert feed(search, frame(110.0, mode='manual')) == []


def test_a_new_phrase_mid_search_stops_it_but_the_same_phrase_does_not():
    search = auto_search()
    assert search.set_phrase('blue shoe') == []
    assert search.set_phrase('red cup') == [vs.mode('follow')]
    assert search.state == 'idle'
    assert search.set_phrase('green box') == []


def test_starting_again_discards_the_old_search():
    search = holding_search()
    assert search.start('red cup', 120.0) == [vs.mode('scan')]
    assert search.state == 'scanning' and search.phrase == 'red cup'
    assert feed(search, frame(119.0), phrase='red cup') == []
    assert feed(search, frame(121.0), phrase='blue shoe') == []


def test_lock_without_a_base_station_still_sends_the_target_and_says_so():
    search = manual_search()
    feed(search, frame(101.0, mode='manual', ros=False))
    messages = feed(search, frame(102.0, mode='manual', ros=False))
    assert [m['type'] for m in messages] == ['target']
    assert 'no base station is connected' in search.message
    assert 'TurtleBot will not move' in search.message


def test_abort_ends_the_search_without_messages():
    search = holding_search()
    search.abort('Lost the bridge.')
    assert search.state == 'idle' and search.message == 'Lost the bridge.'
    Search().abort('nothing to abort')


@pytest.mark.parametrize(('direction', 'pan', 'pitch'), [
    ('left', 5, 0), ('right', -5, 0), ('up', 0, -5), ('down', 0, 5)])
def test_nudges_are_five_degrees_left_is_positive_pan_and_up_is_negative_pitch(direction, pan, pitch):
    message = vs.nudge(direction)
    assert message['type'] == 'nudge'
    assert message['pan'] == pytest.approx(math.radians(pan))
    assert message['pitch'] == pytest.approx(math.radians(pitch))
