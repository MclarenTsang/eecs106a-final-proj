"""object_goal_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed."""
import json

import pytest

import fake_ros


def load(monkeypatch, **params):
    mod = fake_ros.load('eye_perception.object_goal_node', monkeypatch, params)
    return mod.ObjectGoalNode()


def objects_msg(stamp, *objs):
    return fake_ros.String(data=json.dumps({'stamp': stamp, 'frame': 'world', 'objects': list(objs)}))


def bottle(x=1.2, y=0.8):
    return {'label': 'bottle', 'confidence': 0.8, 'x': x, 'y': y, 'z': 0.1, 'radius': 0.06}


def search(node, name='bottle'):
    node.subs['/state'](fake_ros.odometry(0.0, 0.0, 0.0))
    node.subs['/eye/goal_object'](fake_ros.String(data=name))
    for i in range(3):
        node.subs['/eye/objects'](objects_msg(0.1 * i, bottle()))


def status(node):
    return json.loads(node.pubs['/eye/goal_status'].last.data)


def test_search_then_three_detections_publishes_one_goal_in_world(monkeypatch):
    node = load(monkeypatch)
    node.subs['/state'](fake_ros.odometry(0.0, 0.0, 0.0))
    node.subs['/eye/goal_object'](fake_ros.String(data='Bottle'))
    for i in range(2):
        node.subs['/eye/objects'](objects_msg(0.1 * i, bottle()))
    assert node.pubs['/goal'].sent == []
    node.subs['/eye/objects'](objects_msg(0.2, bottle()))
    node.subs['/eye/objects'](objects_msg(0.3, bottle()))        # a fourth changes nothing
    assert len(node.pubs['/goal'].sent) == 1
    goal = node.pubs['/goal'].last
    assert goal.header.frame_id == 'world'
    assert goal.pose.orientation.w == 1.0
    assert (goal.pose.position.x - 1.2) ** 2 + (goal.pose.position.y - 0.8) ** 2 == pytest.approx(0.185 ** 2)


def test_empty_target_cancels_the_goal_once(monkeypatch):
    node = load(monkeypatch)
    search(node)
    node.subs['/eye/goal_object'](fake_ros.String(data=''))
    assert len(node.pubs['/goal'].sent) == 2
    assert node.pubs['/goal'].last.header.frame_id == 'cancel'
    node.subs['/eye/goal_object'](fake_ros.String(data='  '))
    assert len(node.pubs['/goal'].sent) == 2
    assert status(node)['state'] == 'idle'


def test_a_new_target_cancels_the_old_goal(monkeypatch):
    node = load(monkeypatch)
    search(node)
    node.subs['/eye/goal_object'](fake_ros.String(data='chair'))
    assert len(node.pubs['/goal'].sent) == 2
    assert node.pubs['/goal'].last.header.frame_id == 'cancel'
    assert status(node)['target'] == 'chair'


def test_empty_target_without_a_goal_publishes_nothing(monkeypatch):
    node = load(monkeypatch)
    node.subs['/eye/goal_object'](fake_ros.String(data='bottle'))
    node.subs['/eye/goal_object'](fake_ros.String(data=''))
    assert node.pubs['/goal'].sent == []


def test_status_fields_and_timer(monkeypatch):
    node = load(monkeypatch)
    node.timers[0]()
    assert status(node) == {'target': '', 'state': 'idle', 'message': 'Not looking for anything.',
                            'seen': [], 'object': None, 'goal': None}
    search(node)
    got = status(node)
    assert set(got) == {'target', 'state', 'message', 'seen', 'object', 'goal'}
    assert got['target'] == 'bottle'
    assert got['state'] == 'found'
    assert got['seen'] == ['bottle']
    assert got['object'] == [1.2, 0.8]
    assert len(got['goal']) == 2
    # The timer publishes even when nothing changed.
    count = len(node.pubs['/eye/goal_status'].sent)
    node.timers[0]()
    assert len(node.pubs['/eye/goal_status'].sent) == count + 1


def test_status_is_published_at_once_on_a_change_but_not_repeated(monkeypatch):
    node = load(monkeypatch)
    node.subs['/eye/goal_object'](fake_ros.String(data='bottle'))
    assert status(node)['message'] == 'Looking for bottle. Not seen yet.'
    count = len(node.pubs['/eye/goal_status'].sent)
    node.subs['/eye/objects'](objects_msg(0.0))
    assert len(node.pubs['/eye/goal_status'].sent) == count


def test_malformed_json_is_ignored(monkeypatch):
    node = load(monkeypatch)
    search(node)
    before = status(node)
    for bad in ('not json', '[]', '{"stamp": 1.0}', '{"objects": []}',
                '{"stamp": "x", "objects": []}', '{"stamp": 1.0, "objects": 5}'):
        node.subs['/eye/objects'](fake_ros.String(data=bad))
    assert status(node) == before
    assert len(node.pubs['/goal'].sent) == 1


def test_malformed_objects_in_a_good_message_are_skipped(monkeypatch):
    node = load(monkeypatch)
    node.subs['/state'](fake_ros.odometry(0.0, 0.0, 0.0))
    node.subs['/eye/goal_object'](fake_ros.String(data='bottle'))
    for i in range(3):
        node.subs['/eye/objects'](objects_msg(0.1 * i, {'label': 'bottle'}, 7, bottle()))
    assert len(node.pubs['/goal'].sent) == 1


def test_no_state_means_no_goal_and_a_message(monkeypatch):
    node = load(monkeypatch)
    node.subs['/eye/goal_object'](fake_ros.String(data='bottle'))
    for i in range(3):
        node.subs['/eye/objects'](objects_msg(0.1 * i, bottle()))
    assert node.pubs['/goal'].sent == []
    assert 'not known' in status(node)['message']


def test_initial_goal_object_parameter(monkeypatch):
    node = load(monkeypatch, goal_object='Chair')
    assert node.picker.target == 'chair'
    assert status(node)['state'] == 'searching'
