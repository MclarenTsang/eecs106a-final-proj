"""Drive the stack from a parsed transcript, synthetic image and simulated range returns."""
import math

import pytest

from eye_mission.mission import State
from eye_mission.command_parser import open_target
from eye_mission.open_vision import Detection, estimate_target
from rehearse_voice import rehearse
from voice_fixture import BOX, TARGET, target_frame


@pytest.mark.parametrize('seed', range(10))
def test_mission_drives_to_the_approach_point_and_reports(seed):
    name = open_target(('Find the blue shoe, please.', 'Find the backpack, please.')[seed % 2])
    image, camera, intrinsics = target_frame()
    estimate = estimate_target([Detection(BOX, 0.8)], image, camera, intrinsics, phrase=name)
    result = rehearse(name, estimate, seed, sound_pan=0.5)
    assert result['states'] == [State.IDLE, State.TURN_TO_SPEAKER, State.SCAN, State.DRIVE,
                                State.CONFIRM, State.REPORT, State.IDLE]
    assert result['target'] == pytest.approx(TARGET, abs=0.015)
    assert math.dist(result['goal'], TARGET) == pytest.approx(0.30, abs=0.015)
    assert result['reports'] == [f'I am at the {name}.']
    assert not result['collided']
    assert math.dist(result['truth'][:2], result['goal']) < 0.10
