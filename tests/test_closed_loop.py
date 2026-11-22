"""The whole stack against the simulator. A few seconds per run."""
import numpy as np
import pytest

import run_sim

SCENARIOS = ['floor', 'realistic', 'replan', 'occlusion', 'low_camera']


def inside(truth, box):
    x0, y0, x1, y1 = box.bounds
    return (truth[:, 0] > x0) & (truth[:, 0] < x1) & (truth[:, 1] > y0) & (truth[:, 1] < y1)


@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('controller', ['pure_pursuit', 'feedback_lin'])
def test_reaches_the_goal(scenario, controller):
    result = run_sim.run(scenario, controller, seed=0)
    summary = {k: v for k, v in result.items() if k not in ('log', 'sim', 'path')}
    assert result['success'], summary
    assert result['min_clearance'] > 0.0, summary


def test_dropped_box_forces_a_new_route():
    """Without the drop, the robot drives through the spot where the box lands."""
    dropped = run_sim.run('replan', seed=0)
    box = dropped['sim'].world.boxes['drop']
    assert dropped['replans'] >= 2
    assert not inside(np.array(dropped['log']['truth']), box).any()

    undisturbed = run_sim.run('replan', seed=0, overrides={'events': []})
    assert undisturbed['success']
    assert inside(np.array(undisturbed['log']['truth']), box).any()
