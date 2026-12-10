"""GoalPicker: from named-object detections to a goal short of the object. No ROS."""
import math

from eye_perception.object_goal import GoalPicker


def bottle(x=1.2, y=0.8, radius=0.06, confidence=0.8, label='bottle'):
    return {'label': label, 'confidence': confidence, 'x': x, 'y': y, 'z': 0.1, 'radius': radius}


def locate(picker, robot=(0.0, 0.0), start=0.0, **kw):
    """Feed three steady sightings. Returns the goals (None where nothing was sent)."""
    return [picker.update(start + 0.1 * i, [bottle(**kw)], robot) for i in range(3)]


def test_not_located_before_stable_count():
    p = GoalPicker()
    p.set_target('bottle')
    assert p.update(0.0, [bottle()], (0.0, 0.0)) is None
    assert p.update(0.1, [bottle()], (0.0, 0.0)) is None
    assert p.status()['state'] == 'searching'
    assert p.status()['message'] == 'Looking for bottle. Seen it, waiting for a steady position.'


def test_goal_puts_the_robot_front_standoff_short_of_the_object_edge():
    p = GoalPicker()
    p.set_target('bottle')
    goals = locate(p, robot=(0.0, 0.0), x=1.2, y=0.8, radius=0.06)
    assert goals[:2] == [None, None]
    gx, gy = goals[2]
    # object radius 0.06 + robot radius 0.105 + 0.02 between the robot's front and the object
    assert math.isclose(math.hypot(gx - 1.2, gy - 0.8), 0.185, abs_tol=1e-9)
    # On the segment from the object to the robot: same bearing from the object.
    assert math.isclose(math.atan2(gy - 0.8, gx - 1.2), math.atan2(-0.8, -1.2), abs_tol=1e-9)
    status = p.status()
    assert status['state'] == 'found'
    assert status['object'] == [1.2, 0.8]
    assert status['goal'] == [round(gx, 3), round(gy, 3)]
    assert status['message'] == 'Found bottle at (1.20, 0.80). Goal set 0.02 m short of it.'


def test_scattered_sightings_do_not_lock():
    p = GoalPicker()
    p.set_target('bottle')
    goals = [p.update(0.1 * i, [bottle(x=1.0 + 0.4 * i)], (0.0, 0.0)) for i in range(5)]
    assert goals == [None] * 5
    assert p.status()['object'] is None


def test_the_median_not_one_outlier_decides_the_position():
    p = GoalPicker()
    p.set_target('bottle')
    for i, x in enumerate((1.20, 1.22, 1.18)):
        goal = p.update(0.1 * i, [bottle(x=x)], (0.0, 0.0))
    assert goal is not None
    assert p.status()['object'] == [1.2, 0.8]


def test_low_confidence_is_ignored():
    p = GoalPicker()
    p.set_target('bottle')
    assert locate(p, confidence=0.25) == [None] * 3
    assert p.status()['message'] == 'Looking for bottle. Not seen yet.'


def test_label_match_ignores_case_and_spaces():
    p = GoalPicker()
    p.set_target('  BOTTLE ')
    assert p.target == 'bottle'
    assert locate(p, label='Bottle')[2] is not None


def test_most_confident_match_is_used_per_message():
    p = GoalPicker()
    p.set_target('bottle')
    for i in range(3):
        goal = p.update(0.1 * i, [bottle(x=0.2, confidence=0.5), bottle(confidence=0.9),
                                  bottle(label='chair', x=2.0, confidence=0.99)], (0.0, 0.0))
    assert goal is not None
    assert p.status()['object'] == [1.2, 0.8]


def test_a_small_move_sends_nothing_a_big_one_sends_a_new_goal():
    p = GoalPicker()
    p.set_target('bottle')
    assert locate(p)[2] is not None
    # 0.10 m away: inside move_threshold.
    assert locate(p, start=10.0, x=1.30)[2] is None
    # 0.40 m away from where the goal was computed.
    goals = locate(p, start=20.0, x=1.60)
    assert goals[2] is not None
    assert math.isclose(math.hypot(goals[2][0] - 1.6, goals[2][1] - 0.8), 0.185, abs_tol=1e-9)


def test_old_sightings_expire():
    p = GoalPicker()
    p.set_target('bottle')
    p.update(0.0, [bottle()], (0.0, 0.0))
    p.update(0.1, [bottle()], (0.0, 0.0))
    # The third arrives after the first two are older than the 5 s window.
    assert p.update(5.2, [bottle()], (0.0, 0.0)) is None
    assert p.status()['state'] == 'searching'


def test_empty_target_reports_whether_a_goal_was_sent():
    p = GoalPicker()
    assert p.set_target('bottle') is False
    locate(p)
    assert p.set_target('') is True
    assert p.status()['state'] == 'idle'
    assert p.status()['target'] == ''
    assert p.set_target('') is False


def test_no_goal_sent_means_nothing_to_cancel():
    p = GoalPicker()
    p.set_target('bottle')
    p.update(0.0, [bottle()], (0.0, 0.0))
    assert p.set_target('') is False


def test_same_target_again_sends_the_goal_again():
    p = GoalPicker()
    p.set_target('bottle')
    assert locate(p)[2] is not None
    assert p.set_target('bottle') is True
    assert p.status()['state'] == 'searching'
    assert locate(p, start=10.0)[2] is not None


def test_no_robot_pose_sends_nothing_until_there_is_one():
    p = GoalPicker()
    p.set_target('bottle')
    assert locate(p, robot=None) == [None] * 3
    status = p.status()
    assert status['state'] == 'searching'
    assert status['message'] == "Found bottle, but the robot's position is not known yet."
    assert status['object'] == [1.2, 0.8]
    # The next message with a robot pose uses the position already found.
    assert p.update(1.0, [], (0.0, 0.0)) is not None
    assert p.status()['state'] == 'found'


def test_robot_already_close_sends_no_goal():
    p = GoalPicker()
    p.set_target('bottle')
    goals = locate(p, robot=(1.2, 0.63))            # 0.17 m away, inside 0.06 + 0.105 + 0.02
    assert goals == [None] * 3
    status = p.status()
    assert status['state'] == 'found'
    assert status['goal'] is None
    assert status['message'] == 'Already next to the bottle.'
    # No cancel needed: nothing was sent.
    assert p.set_target('') is False


def test_seen_lists_labels_from_the_last_five_seconds():
    p = GoalPicker()
    p.update(0.0, [bottle(label='chair'), bottle(label='Cup')], None)
    p.update(4.0, [bottle(label='bottle')], None)
    assert p.status()['seen'] == ['bottle', 'chair', 'cup']
    p.update(6.0, [bottle(label='bottle')], None)
    assert p.status()['seen'] == ['bottle']
    assert p.status()['target'] == ''


def test_idle_status():
    assert GoalPicker().status() == {'target': '', 'state': 'idle',
                                     'message': 'Not looking for anything.', 'seen': [],
                                     'object': None, 'goal': None}


def test_a_success_message_once_the_robot_gets_to_the_object():
    p = GoalPicker()
    p.set_target('bottle')
    goal = locate(p, robot=(0.0, 0.0), x=1.2, y=0.8, radius=0.06)[2]
    assert not p.check_arrival((0.6, 0.4))                      # still on its way
    assert p.status()['state'] == 'found'
    assert p.check_arrival(goal)                                # at the goal: 2 cm from the bottle
    assert not p.check_arrival(goal)                            # said once
    status = p.status()
    assert status['state'] == 'arrived'
    assert status['message'] == 'Success! The robot made it to the bottle, 2 cm from it.'


def test_no_success_message_without_a_goal_sent():
    p = GoalPicker()
    p.set_target('bottle')
    assert not p.check_arrival((1.0, 0.7))
    assert p.status()['state'] == 'searching'
