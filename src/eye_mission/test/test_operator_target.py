import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import fake_ros
from eye_mission.mission import Inputs, Mission, State
from eye_mission.open_vision import Detection, TargetEstimate, estimate_target
from eye_mission.operator_target import (OperatorTarget, PoseBuffer, TargetResolver,
                                         camera_calibration, locate_box, parse_target)
from eye_perception.tag_localizer import R_CV_BODY

K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1.]])
CAMERA = np.diag([1., -1., -1., 1.])
CAMERA[:3, 3] = (1.5, 1.0, 1.2)
SIZE = (640, 480)
ARENA = (3.0, 2.0)
SHOE = (350., 225., 430., 280.)
CONTACT = (1.668, 0.904)
NS = 1_000_000_000


def message(**changes):
    data = {'phrase': 'blue shoe', 'box': [350, 225, 430, 280], 'score': 0.41, 'stamp_ns': 5 * NS}
    data.update(changes)
    return json.dumps(data)


def test_parse_accepts_the_contract_message():
    assert parse_target(message()) == OperatorTarget('blue shoe', SHOE, 0.41, 5 * NS)


@pytest.mark.parametrize('text', [
    None, b'', '', 'not json', '[]', '"x"', '7', 'null', '{}',
    message(phrase=''), message(phrase='   '), message(phrase='x' * 49), message(phrase=7),
    message(box=[1, 2, 3]), message(box=[1, 2, 3, 4, 5]), message(box='1234'),
    message(box=[10, 10, 10, 20]), message(box=[10, 10, 20, 10]), message(box=[20, 10, 10, 20]),
    message(box=[1, 2, 3, None]), message(box=[1, 2, 3, '4']), message(box=[1, 2, 3, True]),
    message(score='high'), message(score=None), message(score=True),
    message(stamp_ns=1.5), message(stamp_ns='5'), message(stamp_ns=None), message(stamp_ns=True),
    '{"phrase": "a", "box": [0, 0, NaN, 5], "score": 0.5, "stamp_ns": 1}',
    '{"phrase": "a", "box": [0, 0, Infinity, 5], "score": 0.5, "stamp_ns": 1}',
    '{"phrase": "a", "box": [0, 0, 4, 5], "score": NaN, "stamp_ns": 1}',
    '{"phrase": "a", "box": [0, 0, 4, 5], "score": 0.5}',
])
def test_parse_rejects_bad_input_without_raising(text):
    assert parse_target(text) is None


def test_parse_survives_absurdly_nested_json():
    assert parse_target('[' * 100_000) is None


def test_parse_allows_a_phrase_of_exactly_the_limit():
    assert parse_target(message(phrase='x' * 48)).phrase == 'x' * 48


def test_pose_buffer_returns_the_nearest_pose_within_half_a_second():
    poses = PoseBuffer()
    poses.add(10 * NS, 'a')
    poses.add(11 * NS, 'b')
    assert poses.nearest(10 * NS + 100_000_000) == 'a'
    assert poses.nearest(11 * NS - 100_000_000) == 'b'
    assert poses.nearest(10 * NS - 500_000_000) == 'a'
    assert poses.nearest(10 * NS - 500_000_001) is None
    assert poses.nearest(13 * NS) is None
    assert PoseBuffer().nearest(0) is None


def test_pose_buffer_keeps_six_seconds():
    poses = PoseBuffer()
    for second in range(0, 20):
        poses.add(second * NS, second)
    assert poses.nearest(13 * NS) == 13          # newest 19 s, so 13 s is the oldest kept
    assert poses.nearest(12 * NS) is None
    assert poses.nearest(19 * NS) == 19


def test_pose_buffer_copes_with_late_arrivals():
    poses = PoseBuffer()
    poses.add(10 * NS, 'new')
    poses.add(9 * NS, 'late')
    poses.add(2 * NS, 'too old')
    assert poses.nearest(9 * NS) == 'late'
    assert poses.nearest(2 * NS) is None


def test_locate_box_matches_estimate_target_for_the_same_box():
    image = np.zeros((480, 640, 3), np.uint8)
    expected = estimate_target([Detection(SHOE, 0.41)], image, CAMERA, K, arena=ARENA)
    found = locate_box(SHOE, SIZE, CAMERA, K, None, ARENA)
    assert found.status == 'located' and found.contact == pytest.approx(CONTACT)
    assert found == expected


@pytest.mark.parametrize('box', [
    (0., 225., 430., 280.),            # touches the left edge
    (350., 225., 640., 280.),          # touches the right edge
    (350., 225., 355., 280.),          # too narrow
    (200., 100., 500., 300.),          # far too large for one object on the floor
    (350., 225., 351., 226.),          # smaller than the minimum footprint
    (350., 100., 430., 105.),          # near the horizon: nearly horizontal rays
    (350., 280., 430., 225.),          # upside down
    (350., float('nan'), 430., 280.),
])
def test_locate_box_refuses_unsafe_boxes(box):
    assert locate_box(box, SIZE, CAMERA, K, None, ARENA) == TargetEstimate('unsafe_contact')


def test_locate_box_refuses_a_contact_outside_the_arena():
    assert locate_box(SHOE, SIZE, CAMERA, K, None, (1.0, 1.0)).status == 'unsafe_contact'


def test_locate_box_validates_the_calibration_like_estimate_target():
    with pytest.raises(ValueError):
        locate_box(SHOE, SIZE, np.eye(4) * 2, K, None, ARENA)
    with pytest.raises(ValueError):
        locate_box(SHOE, SIZE, CAMERA, K, np.array([np.nan] * 5), ARENA)
    with pytest.raises(ValueError):
        locate_box(SHOE, SIZE, CAMERA, K, None, (0.1, 2.0))


# --- TargetResolver ----------------------------------------------------------------------------

ROBOT = (0.3, 0.3, 0.0)
CALIBRATION = (SIZE, K, np.zeros(5))


def target(**changes):
    return parse_target(message(**changes))


def poses_at(*stamps):
    poses = PoseBuffer()
    for stamp in stamps:
        poses.add(stamp, CAMERA)
    return poses


def test_resolver_places_a_target_the_mission_can_drive_to():
    resolver = TargetResolver()
    assert resolver.accept(target(), 10 * NS)
    result = resolver.poll(11 * NS, poses_at(5 * NS), CALIBRATION, ROBOT, ARENA)
    assert result.phrase == 'blue shoe' and result.say is None
    assert result.contact == pytest.approx(CONTACT)
    assert not resolver.busy
    mission = Mission()
    mission.step(Inputs(1.0, command=result.phrase))
    assert mission.state is State.SCAN
    goal = mission.step(Inputs(2.0, pose=ROBOT, target=result.contact)).goal
    assert mission.state is State.DRIVE
    assert math.dist(goal, CONTACT) == pytest.approx(0.30)


def test_resolver_takes_one_target_at_a_time():
    resolver = TargetResolver()
    assert resolver.accept(target(), 0)
    assert not resolver.accept(target(phrase='red cup'), 1)
    assert resolver.target.phrase == 'blue shoe'


def test_resolver_waits_for_a_late_pose_then_succeeds():
    resolver = TargetResolver()
    resolver.accept(target(), 10 * NS)
    poses = PoseBuffer()
    assert resolver.poll(11 * NS, poses, CALIBRATION, ROBOT, ARENA) is None
    assert resolver.poll(12 * NS, poses_at(1 * NS), CALIBRATION, ROBOT, ARENA) is None
    assert resolver.busy
    assert resolver.poll(12 * NS, poses_at(5 * NS), CALIBRATION, ROBOT, ARENA).contact


@pytest.mark.parametrize(('calibration', 'robot'), [(None, ROBOT), (CALIBRATION, None)])
def test_resolver_waits_for_camera_info_and_a_fresh_robot_state(calibration, robot):
    resolver = TargetResolver()
    resolver.accept(target(), 10 * NS)
    assert resolver.poll(12 * NS, poses_at(5 * NS), calibration, robot, ARENA) is None
    result = resolver.poll(13 * NS, poses_at(5 * NS), calibration, robot, ARENA)
    assert result.contact is None and 'not up to date' in result.say and not resolver.busy


def test_resolver_reports_a_missing_camera_pose_after_three_seconds():
    resolver = TargetResolver()
    resolver.accept(target(), 10 * NS)
    assert resolver.poll(13 * NS - 1, poses_at(), CALIBRATION, ROBOT, ARENA) is None
    result = resolver.poll(13 * NS, poses_at(), CALIBRATION, ROBOT, ARENA)
    assert result.contact is None
    assert result.say == 'I could not tell where the camera was looking when it saw the blue shoe.'
    assert resolver.poll(14 * NS, poses_at(), CALIBRATION, ROBOT, ARENA) is None


def test_resolver_reports_a_box_that_cannot_be_placed_on_the_floor():
    resolver = TargetResolver()
    resolver.accept(target(box=[0, 225, 430, 280]), 10 * NS)
    result = resolver.poll(10 * NS, poses_at(5 * NS), CALIBRATION, ROBOT, ARENA)
    assert result.contact is None and result.say == 'I could not place the blue shoe on the floor.'


def test_resolver_reports_bad_calibration_as_not_placed():
    resolver = TargetResolver()
    resolver.accept(target(), 10 * NS)
    result = resolver.poll(10 * NS, poses_at(5 * NS), (SIZE, K, np.zeros(5)), ROBOT, (0.1, 0.1))
    assert result.contact is None and 'could not place' in result.say


def test_resolver_reports_no_safe_approach_point():
    resolver = TargetResolver()
    resolver.accept(target(), 10 * NS)
    near = (1.6, 0.9, 0.0)                       # already within the standoff of the target
    result = resolver.poll(10 * NS, poses_at(5 * NS), CALIBRATION, near, ARENA)
    assert result.contact is None
    assert result.say == 'I found the blue shoe, but there is no safe approach point.'


def test_camera_calibration_reads_a_camera_info_like_message():
    info = SimpleNamespace(distortion_model='plumb_bob', k=K.ravel().tolist(), d=[0.0] * 5,
                           width=640, height=480)
    size, intrinsics, distortion = camera_calibration(info)
    assert size == (640, 480) and (intrinsics == K).all() and distortion.shape == (5,)
    for bad in (dict(distortion_model='fisheye'), dict(k=[0.0] * 9), dict(k=[1.0] * 4),
                dict(k=[float('nan')] * 9)):
        assert camera_calibration(SimpleNamespace(**dict(vars(info), **bad))) is None


# --- the node, run against fake ROS (tests/fake_ros.py) -----------------------------------------

def camera_pose_message(seconds):
    """A /eye/camera_pose whose optical transform is CAMERA."""
    rotation = CAMERA[:3, :3] @ R_CV_BODY
    rvec = cv2.Rodrigues(rotation)[0].ravel()
    angle = float(np.linalg.norm(rvec))
    axis = rvec / angle
    msg = fake_ros.stamped(fake_ros.PoseStamped(), seconds)
    msg.header.frame_id = 'world'
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = CAMERA[:3, 3]
    q = msg.pose.orientation
    q.x, q.y, q.z = (axis * math.sin(angle / 2)).tolist()
    q.w = math.cos(angle / 2)
    return msg


class Rig:
    """An operator-mode RehearsalNode with a settable clock and the sensors it needs."""

    def __init__(self, monkeypatch, **params):
        params.setdefault('target_source', 'operator')
        self.mod = fake_ros.load('eye_mission.rehearsal_node', monkeypatch, params)
        self.node = self.mod.RehearsalNode()
        self.now = 10 * NS
        self.node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(
            nanoseconds=self.now, to_msg=lambda: SimpleNamespace(sec=0, nanosec=0)))
        self.place, self.tick = self.node.timers

    def sensors(self, robot=(0.3, 0.3, 0.0), pose_at=5.0):
        subs = self.node.subs
        if pose_at is not None:
            subs['/eye/camera_pose'](camera_pose_message(pose_at))
        subs['/camera_info'](fake_ros.camera_info(K, d=[0.0] * 5, width=640, height=480))
        state = fake_ros.stamped(fake_ros.odometry(*robot), self.now / NS)
        state.header.frame_id = 'world'
        subs['/state'](state)

    def send(self, **changes):
        self.node.subs['/eye/operator_target'](fake_ros.String(data=message(**changes)))

    def run(self, seconds=0.0):
        """Advance the clock and run both timers once."""
        self.now += int(seconds * NS)
        self.place()
        self.tick()

    @property
    def reports(self):
        return [msg.data for msg in self.node.pubs['/eye/voice_report'].sent]


def test_operator_target_starts_the_mission_and_drives_to_the_approach_point(monkeypatch):
    rig = Rig(monkeypatch, goal_topic='/goal', plan_topic='/plan')
    rig.sensors()
    rig.send()
    rig.run()
    assert rig.node.mission.state is State.SCAN and rig.node.mission.name == 'blue shoe'
    rig.run(0.1)
    assert rig.node.mission.state is State.DRIVE
    goal = rig.node.pubs['/goal'].last.pose.position
    assert math.dist((goal.x, goal.y), CONTACT) == pytest.approx(0.30)
    assert '/eye/voice_goal' not in rig.node.pubs and '/plan' in rig.node.subs
    assert rig.reports == []


def test_operator_target_mode_loads_no_model_and_ignores_transcripts(monkeypatch):
    rig = Rig(monkeypatch)
    assert rig.node.vision is None
    assert '/eye/voice_transcript' not in rig.node.subs
    assert '/eye/operator_target' in rig.node.subs
    assert '/eye/voice_goal' in rig.node.pubs and '/eye/voice_plan' in rig.node.subs


def test_operator_target_waits_for_the_camera_pose_that_arrives_late(monkeypatch):
    rig = Rig(monkeypatch)
    rig.sensors(pose_at=None)
    rig.send()
    rig.run(1.0)
    assert rig.node.mission.state is State.IDLE and rig.reports == []
    rig.sensors(pose_at=5.2)
    rig.run(0.2)
    rig.run(0.1)
    assert rig.node.mission.state is State.DRIVE


def test_operator_target_without_a_pose_is_reported_once(monkeypatch):
    rig = Rig(monkeypatch)
    rig.sensors(pose_at=9.0)                       # a pose, but 4 s from the frame
    rig.send()
    rig.run(2.0)
    assert rig.reports == []
    rig.sensors(pose_at=None)
    rig.run(1.0)
    rig.sensors(pose_at=None)
    rig.run(1.0)
    assert rig.reports == ['I could not tell where the camera was looking when it saw the blue shoe.']
    assert rig.node.mission.state is State.IDLE and not rig.node.pubs['/eye/voice_goal'].sent


def test_operator_target_reports_an_unplaceable_box_and_an_unreachable_one(monkeypatch):
    rig = Rig(monkeypatch)
    rig.sensors()
    rig.send(box=[0, 225, 430, 280])
    rig.run()
    rig.send()
    rig.sensors(robot=(1.6, 0.9, 0.0))
    rig.run(0.1)
    assert rig.reports == ['I could not place the blue shoe on the floor.',
                           'I found the blue shoe, but there is no safe approach point.']
    assert rig.node.mission.state is State.IDLE


def test_operator_target_is_ignored_while_a_mission_runs_and_malformed_ones_are_dropped(monkeypatch):
    rig = Rig(monkeypatch)
    rig.sensors()
    rig.send(phrase='')
    rig.node.subs['/eye/operator_target'](fake_ros.String(data='nonsense'))
    rig.run()
    assert rig.node.mission.state is State.IDLE and not rig.node.resolver.busy
    rig.send()
    rig.run()
    rig.run(0.1)
    assert rig.node.mission.state is State.DRIVE
    rig.send(phrase='red cup')
    rig.run(0.1)
    assert not rig.node.resolver.busy and rig.node.mission.name == 'blue shoe'


def test_camera_source_keeps_the_voice_wiring_and_runs_on_memory_without_a_model(monkeypatch, tmp_path):
    memory_only = fake_ros.load('eye_mission.rehearsal_node', monkeypatch).RehearsalNode()
    assert memory_only.vision is None and '/eye/voice_transcript' in memory_only.subs
    assert any('already seen' in text for _, text in memory_only.logger.lines)
    mod = fake_ros.load('eye_mission.rehearsal_node', monkeypatch,
                        {'open_model_dir': str(tmp_path)})
    monkeypatch.setattr(mod, 'VisionWorker', lambda infer, prepare=None: 'worker')
    node = mod.RehearsalNode()
    assert node.vision == 'worker' and node.poses is None
    assert '/eye/voice_transcript' in node.subs and '/eye/voice_plan' in node.subs
    assert '/eye/voice_goal' in node.pubs and '/eye/operator_target' not in node.subs
    with pytest.raises(ValueError, match='target_source'):
        fake_ros.load('eye_mission.rehearsal_node', monkeypatch,
                      {'target_source': 'lidar'}).RehearsalNode()
