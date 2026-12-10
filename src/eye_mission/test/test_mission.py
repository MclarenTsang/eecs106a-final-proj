import math

import pytest

from eye_estimation.head_tracker import search_pan
from eye_mission import mission as m
from eye_mission.mission import Inputs, Mission, State

TARGET = (2.0, 1.0)
START = (0.0, 1.0)
APPROACH = (1.7, 1.0)          # 0.3 m from TARGET toward START


def at(mission, t, **kw):
    """One step with the robot at START unless the test says otherwise."""
    kw.setdefault('pose', (*START, 0.0))
    return mission.step(Inputs(t, **kw))


def mission_in(state):
    """A mission that has just entered `state`, by the real route. SCAN begins at TURN_TIME,
    DRIVE one second later, CONFIRM one second after that."""
    mission = Mission()
    at(mission, 0.0, command='red box', sound_pan=0.4)
    for next_state, kwargs in [(State.SCAN, dict(t=m.TURN_TIME)),
                               (State.DRIVE, dict(t=m.TURN_TIME + 1, target=TARGET)),
                               (State.CONFIRM, dict(t=m.TURN_TIME + 2, pose=(*APPROACH, 0.0)))]:
        if mission.state is state:
            break
        at(mission, **kwargs)
        assert mission.state is next_state
    return mission


def test_idle_does_nothing_without_a_command():
    mission = Mission()
    out = at(mission, 0.0, target=TARGET, sound_pan=0.3)
    assert mission.state is State.IDLE
    assert (out.goal, out.pan, out.say) == (None, None, None)


def test_command_turns_the_head_to_the_speaker():
    mission = Mission()
    out = at(mission, 0.0, command='red box', sound_pan=0.4)
    assert mission.state is State.TURN_TO_SPEAKER
    assert out.pan == 0.4 and out.goal is None


def test_command_without_a_sound_direction_goes_straight_to_scan():
    mission = Mission()
    out = at(mission, 0.0, command='red box')
    assert mission.state is State.SCAN
    assert out.pan == search_pan(0.0)


def test_turn_ends_after_a_fixed_time_and_holds_the_pan_until_then():
    mission = Mission()
    at(mission, 0.0, command='red box', sound_pan=0.4)
    assert at(mission, m.TURN_TIME - 0.1, sound_pan=-1.0).pan == 0.4   # a new sound is ignored
    assert mission.state is State.TURN_TO_SPEAKER
    at(mission, m.TURN_TIME)
    assert mission.state is State.SCAN


def test_scan_sweeps_the_head_from_the_moment_it_starts():
    mission = mission_in(State.SCAN)
    t0 = m.TURN_TIME
    out = at(mission, t0 + 3.0)
    assert mission.state is State.SCAN
    assert out.pan == pytest.approx(search_pan(3.0))


def test_scan_finding_the_target_starts_the_drive_with_an_approach_point():
    mission = mission_in(State.SCAN)
    out = at(mission, 3.0, target=TARGET)
    assert mission.state is State.DRIVE
    assert out.goal == pytest.approx(APPROACH)
    assert out.pan is None                         # the mission lets go of the head


def test_approach_point_is_on_the_line_from_the_target_to_the_robot_at_drive_start():
    mission = mission_in(State.SCAN)
    at(mission, 3.0, target=(1.0, 1.0), pose=(0.0, 4.0, 0.0))
    assert mission.approach == pytest.approx(
        (1.0 - 0.3 / math.sqrt(10), 1.0 + 0.9 / math.sqrt(10)))
    # moving robot does not move the goal
    out = at(mission, 4.0, target=(1.0, 1.0), pose=(0.0, 3.0, 0.0), path_empty=False)
    assert out.goal == pytest.approx(mission.approach)
    assert math.dist(mission.approach, (1.0, 1.0)) == pytest.approx(m.APPROACH)


def test_scan_times_out_with_not_found_and_says_so_once():
    mission = mission_in(State.SCAN)
    t0 = m.TURN_TIME
    out = at(mission, t0 + m.SCAN_TIMEOUT - 0.1)
    assert mission.state is State.SCAN and out.say is None
    out = at(mission, t0 + m.SCAN_TIMEOUT)
    assert mission.state is State.NOT_FOUND
    assert 'could not find the red box' in out.say
    out = at(mission, t0 + m.SCAN_TIMEOUT + 0.05)
    assert mission.state is State.IDLE and out.say is None


def test_drive_keeps_publishing_the_goal_until_arrival():
    mission = mission_in(State.DRIVE)
    for x in (0.2, 0.8, 1.5):                      # 1.5 is 0.2 m short of the approach point
        out = at(mission, 5.0 + x, pose=(x, 1.0, 0.0))
        assert mission.state is State.DRIVE
        assert out.goal == pytest.approx(APPROACH)


def test_arrival_within_tolerance_starts_confirm():
    mission = mission_in(State.DRIVE)
    at(mission, 6.0, pose=(APPROACH[0] - m.ARRIVE_TOL - 0.01, 1.0, 0.0))
    assert mission.state is State.DRIVE
    out = at(mission, 6.1, pose=(APPROACH[0] - m.ARRIVE_TOL + 0.001, 1.0, 0.0))
    assert mission.state is State.CONFIRM
    assert out.goal is None


def test_empty_plan_reports_no_route_once():
    mission = mission_in(State.DRIVE)
    t0 = m.TURN_TIME + 1
    out = at(mission, t0 + m.PLAN_WAIT, path_empty=True)
    assert mission.state is State.REPORT
    assert 'no route' in out.say and out.goal is None
    out = at(mission, t0 + m.PLAN_WAIT + 0.05, path_empty=True)
    assert mission.state is State.IDLE and out.say is None


def test_empty_plan_is_ignored_while_the_planner_has_not_answered_yet():
    mission = mission_in(State.DRIVE)
    out = at(mission, m.TURN_TIME + 1 + m.PLAN_WAIT - 0.1, path_empty=True)
    assert mission.state is State.DRIVE and out.say is None


def test_confirm_passes_when_the_range_matches():
    mission = mission_in(State.CONFIRM)
    expected = math.dist(APPROACH, TARGET)
    out = at(mission, 9.0, pose=(*APPROACH, 0.0), lidar_range=expected + m.RANGE_TOL - 0.001)
    assert mission.state is State.REPORT
    assert out.say == 'I am at the red box.'


def test_confirm_waits_for_a_matching_range_then_fails_at_the_timeout():
    mission = mission_in(State.CONFIRM)
    t0 = m.TURN_TIME + 2
    wrong = math.dist(APPROACH, TARGET) + m.RANGE_TOL + 0.05
    out = at(mission, t0 + 0.5, pose=(*APPROACH, 0.0), lidar_range=wrong)
    assert mission.state is State.CONFIRM and out.say is None
    out = at(mission, t0 + m.CONFIRM_TIMEOUT, pose=(*APPROACH, 0.0), lidar_range=wrong)
    assert mission.state is State.REPORT
    assert 'could not confirm' in out.say


def test_confirm_without_any_range_fails_after_the_timeout():
    mission = mission_in(State.CONFIRM)
    t0 = m.TURN_TIME + 2
    out = at(mission, t0 + m.CONFIRM_TIMEOUT - 0.1, pose=(*APPROACH, 0.0))
    assert mission.state is State.CONFIRM and out.say is None
    out = at(mission, t0 + m.CONFIRM_TIMEOUT, pose=(*APPROACH, 0.0))
    assert mission.state is State.REPORT
    assert 'could not confirm' in out.say


def test_confirmed_and_not_confirmed_sentences_differ():
    ok = mission_in(State.CONFIRM)
    bad = mission_in(State.CONFIRM)
    said_ok = at(ok, 9.0, pose=(*APPROACH, 0.0), lidar_range=math.dist(APPROACH, TARGET)).say
    said_bad = at(bad, 20.0, pose=(*APPROACH, 0.0)).say
    assert said_ok and said_bad and said_ok != said_bad


def test_report_says_its_sentence_once_then_a_new_command_starts_a_new_mission():
    mission = mission_in(State.CONFIRM)
    first = at(mission, 9.0, pose=(*APPROACH, 0.0), lidar_range=math.dist(APPROACH, TARGET))
    assert first.say
    sentences = [at(mission, 9.05 + k * 0.05).say for k in range(5)]
    assert sentences == [None] * 5 and mission.state is State.IDLE
    out = at(mission, 10.0, command='door', sound_pan=-0.2)
    assert mission.state is State.TURN_TO_SPEAKER and out.pan == -0.2


def test_commands_are_ignored_while_a_mission_runs():
    mission = mission_in(State.SCAN)
    at(mission, 2.0, command='door', sound_pan=1.0)
    assert mission.state is State.SCAN
    at(mission, 3.0, target=TARGET)
    assert at(mission, 3.1, command='door').say is None
    assert mission.name == 'red box' and mission.state is State.DRIVE


def test_second_mission_forgets_the_first_target():
    mission = mission_in(State.CONFIRM)
    at(mission, 9.0, pose=(*APPROACH, 0.0), lidar_range=math.dist(APPROACH, TARGET))
    at(mission, 9.1)
    at(mission, 10.0, command='door')
    assert mission.state is State.SCAN and mission.target is None


# Remembered objects, the approach chooser and camera confirmation ------------------------------

def test_remembered_target_skips_the_turn_and_scan_and_drives():
    mission = Mission()
    out = at(mission, 0.0, command='red box', sound_pan=0.4, remembered=TARGET)
    assert mission.state is State.DRIVE
    assert mission.target == TARGET
    assert out.goal == pytest.approx(APPROACH) and out.pan is None


def test_chooser_sets_the_approach_for_remembered_and_scanned_targets():
    calls = []

    def choose(target, pose):
        calls.append((target, pose))
        return (2.0, 1.4)

    mission = Mission(choose=choose)
    assert at(mission, 0.0, command='red box', remembered=TARGET).goal == (2.0, 1.4)
    assert calls == [(TARGET, (*START, 0.0))]

    mission = Mission(choose=choose)
    at(mission, 0.0, command='white shoe')
    assert at(mission, 1.0, target=TARGET).goal == (2.0, 1.4)
    assert mission.state is State.DRIVE


def test_no_reachable_spot_reports_no_route_once():
    mission = Mission(choose=lambda target, pose: None)
    out = at(mission, 0.0, command='red box', remembered=TARGET)
    assert mission.state is State.REPORT
    assert out.say == 'I found the red box, but there is no route to it.' and out.goal is None
    assert at(mission, 0.1).say is None and mission.state is State.IDLE


def test_camera_confirmation_passes_without_a_lidar_range():
    mission = mission_in(State.CONFIRM)
    out = at(mission, m.TURN_TIME + 2.1, pose=(*APPROACH, 0.0), target_confirmed=True)
    assert mission.state is State.REPORT and out.say == 'I am at the red box.'
