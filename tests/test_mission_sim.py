"""Drive the stack from a parsed transcript, synthetic image and simulated range returns."""
import math

import pytest

from eye_mission.mission import State
from rehearse_voice import TARGET, rehearse


@pytest.mark.parametrize('seed', range(10))
def test_mission_drives_to_the_approach_point_and_reports(seed):
    name = ('red ball', 'blue box')[seed % 2]
    result = rehearse(f'Find the {name}, please.', seed, sound_pan=0.5)
    assert result['states'] == [State.IDLE, State.TURN_TO_SPEAKER, State.SCAN, State.DRIVE,
                                State.CONFIRM, State.REPORT, State.IDLE]
    assert result['target'] == pytest.approx(TARGET, abs=0.015)
    assert math.dist(result['goal'], TARGET) == pytest.approx(0.30, abs=0.015)
    assert result['reports'] == [f'I am at the {name}.']
    assert not result['collided']
    assert math.dist(result['truth'][:2], result['goal']) < 0.10
