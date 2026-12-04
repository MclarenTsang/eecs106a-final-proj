import json
import math
from threading import Event

import cv2
import numpy as np
import pytest

from eye_mission.command_parser import open_target
from eye_mission.mission import Inputs, Mission, State
from eye_mission.open_vision import Detection, TargetEstimate, estimate_target, reachable_contact
from eye_mission.vision_worker import FrameTag, VisionWorker
from inspect_open_target import main


IMAGE = np.zeros((480, 640, 3), np.uint8)
K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1.]])
CAMERA = np.diag([1., -1., -1., 1.])
CAMERA[:3, 3] = (1.5, 1.0, 1.2)
ARENA = (3.0, 2.0)
SHOE = Detection((350., 225., 430., 280.), 0.41)
DUPLICATE = Detection((354., 227., 427., 281.), 0.31)
SECOND_SHOE = Detection((455., 215., 513., 273.), 0.17)
CONTACT = (1.668, 0.904)


@pytest.mark.parametrize(('command', 'target'), [
    ('Reachy, please find the black sneaker.', 'black sneaker'),
    ('Ricci, please find the blue shoe.', 'blue shoe'),
    ('Hey Reachy, could you take me to a small blue lunch box?', 'small blue lunch box'),
    ('Find the high-top shoe, please.', 'high-top shoe'),
    ('go to the potted plant', 'potted plant'),
])
def test_open_command_keeps_the_description(command, target):
    assert open_target(command) == target


@pytest.mark.parametrize('command', [
    'the black sneaker', "don't find the sneaker", 'don’t find the sneaker',
    'find no sneaker', 'find a sneaker or the red cup', 'find the left and right sneakers',
    'find a sneaker and find the key', 'find the sneaker, find the mug',
    'find a sneaker. Go to the mug.', 'find a sneaker then drive', 'find the sneaker instead',
    'Can you not find the shoe?', 'find the box next to the chair', 'find two sneakers',
    'find a very very very very very very long description', 'find the',
])
def test_open_command_rejects_unbounded_or_nonintentional_requests(command):
    assert open_target(command) is None


def test_command_to_mission_uses_single_projected_match_and_preserves_standoff():
    def fake_predictor(image, query):
        assert image is IMAGE and query == 'black sneaker'
        return [DUPLICATE, SHOE, Detection((20., 20., 50., 50.), 0.11)]

    mission = Mission()
    name = open_target('Reachy, find the black sneaker')
    robot_pose = (0.3, 0.3, 0.0)
    assert mission.step(Inputs(1.0, command=name)).goal is None
    assert mission.state is State.SCAN
    result = estimate_target(fake_predictor(IMAGE, name), IMAGE, CAMERA, K, arena=ARENA, phrase=name)
    assert result.status == 'located' and result.contact == pytest.approx(CONTACT)
    assert reachable_contact(result, robot_pose, ARENA)
    goal = mission.step(Inputs(2.0, pose=robot_pose, target=result.contact)).goal
    assert mission.state is State.DRIVE
    assert math.dist(goal, CONTACT) == pytest.approx(0.30)
    assert math.dist(goal, robot_pose[:2]) < math.dist(CONTACT, robot_pose[:2])


def test_distinct_credible_matches_end_the_mission_without_a_goal():
    result = estimate_target([SHOE, SECOND_SHOE], IMAGE, CAMERA, K)
    assert result == TargetEstimate('ambiguous')
    mission = Mission()
    mission.step(Inputs(1.0, command='black sneaker'))
    output = mission.step(Inputs(2.0, target_ambiguous=result.status == 'ambiguous'))
    assert output.goal is None and 'more than one match' in output.say


def test_confident_wrong_colour_never_becomes_a_navigation_target():
    image = IMAGE.copy()
    image[225:280, 350:430] = (255, 0, 0)
    assert estimate_target([SHOE], image, CAMERA, K, phrase='small blue shoe').status == 'located'
    result = estimate_target([SHOE], image, CAMERA, K, phrase='red shoe')
    assert result == TargetEstimate('colour_mismatch')
    assert not reachable_contact(result, (0.3, 0.3, 0.0), ARENA)


@pytest.mark.parametrize(('detections', 'status'), [
    ([], 'low_confidence'), ([Detection(SHOE.box, 0.19)], 'low_confidence'),
    ([Detection((0., 225., 100., 280.), 0.41)], 'unsafe_contact'),
    ([Detection((350., 225., 354., 230.), 0.41)], 'unsafe_contact'),
    ([Detection((30., 60., 600., 420.), 0.41)], 'unsafe_contact'),
    ([Detection((350., 225., 430., 479.), 0.41)], 'unsafe_contact'),
])
def test_weak_clipped_or_implausible_detections_have_no_contact(detections, status):
    assert estimate_target(detections, IMAGE, CAMERA, K) == TargetEstimate(status)


def test_rejects_out_of_arena_shallow_and_backwards_rays():
    assert estimate_target([SHOE], IMAGE, CAMERA, K, arena=(1.5, 1.0)).contact is None
    horizontal = np.array([[0., 0., 1., 1.5], [-1., 0., 0., 1.], [0., -1., 0., 1.2],
                           [0., 0., 0., 1.]])
    assert estimate_target([SHOE], IMAGE, horizontal, K).contact is None
    upward = np.eye(4)
    upward[:3, 3] = (1.5, 1.0, 1.2)
    assert estimate_target([SHOE], IMAGE, upward, K).contact is None
    invalid = CAMERA.copy()
    invalid[2, 2] = 0.
    with pytest.raises(ValueError, match='rigid'):
        estimate_target([SHOE], IMAGE, invalid, K)


def test_excludes_nearby_contacts_and_goals_close_to_the_arena_edge_or_projected_box():
    result = estimate_target([SHOE], IMAGE, CAMERA, K)
    assert not reachable_contact(result, (1.5, 0.9, 0.), ARENA)
    deeper = estimate_target([Detection((350., 190., 430., 280.), 0.41)], IMAGE, CAMERA, K)
    assert not reachable_contact(deeper, (CONTACT[0], 2.0, 0.), ARENA)
    at_edge = TargetEstimate('located', (0.05, 1.0), result.footprint)
    assert not reachable_contact(at_edge, (0.05, 0.1, 0.), ARENA)


@pytest.mark.parametrize(('mission', 'starts', 'now', 'expected'), [
    (2, 90, 140, CONTACT), (1, 90, 140, None), (2, 101, 140, None),
    (2, 90, 151, None), (2, 90, 99, None),
])
def test_worker_never_queues_and_rejects_old_mission_or_frame(mission, starts, now, expected):
    entered, finish = Event(), Event()

    def infer():
        entered.set()
        assert finish.wait(2)
        return CONTACT

    worker = VisionWorker(infer)
    try:
        assert worker.submit(FrameTag(2, 100))
        assert entered.wait(2)
        assert worker.poll(mission, starts, now, 50) is None
        assert not worker.submit(FrameTag(2, 110))
        finish.set()
        worker._pending[1].result(timeout=2)
        assert worker.poll(mission, starts, now, 50) == expected
        assert not worker.busy
    finally:
        finish.set()
        worker.close()


def test_worker_accepts_frames_only_after_preparation():
    finish = Event()
    worker = VisionWorker(lambda: CONTACT, prepare=lambda: finish.wait(2))
    try:
        assert not worker.ready()
        assert not worker.submit(FrameTag(2, 100))
        finish.set()
        assert worker._preparation.result(timeout=2)
        assert worker.ready()
        assert worker.submit(FrameTag(2, 100))
    finally:
        finish.set()
        worker.close()


def test_inspector_only_projects_with_matching_explicit_calibration(tmp_path, capsys):
    image = tmp_path / 'camera.png'
    assert cv2.imwrite(str(image), IMAGE)
    arguments = ['--text', 'find a black sneaker', '--image', str(image), '--model-dir', str(tmp_path)]
    fake = lambda model_dir, image_size: lambda image, phrase: [SHOE]
    assert main(arguments, predictor_factory=fake) == 0
    raw = json.loads(capsys.readouterr().out)
    assert raw['detections'][0]['xyxy'] == list(SHOE.box)
    assert 'contact_xy_m' not in raw
    calibration = tmp_path / 'calibration.json'
    values = dict(image_size=[640, 480], optical_to_world=CAMERA.tolist(), intrinsics=K.tolist(),
                  distortion=[], arena=ARENA)
    calibration.write_text(json.dumps(values))
    assert main(arguments + ['--calibration', str(calibration)], predictor_factory=fake) == 0
    assert json.loads(capsys.readouterr().out)['contact_xy_m'] == pytest.approx(CONTACT)
    calibration.write_text(json.dumps(dict(values, image_size=[320, 240])))
    with pytest.raises(SystemExit) as error:
        main(arguments + ['--calibration', str(calibration)], predictor_factory=fake)
    assert error.value.code == 2
