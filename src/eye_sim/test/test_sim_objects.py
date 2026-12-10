"""The /eye/objects message, the `search` scenario and the sim launch file. No ROS needed."""
import json
import math
import os
import re

from eye_sim.objects import objects_message
from eye_sim.scenarios import SCENARIOS
from eye_sim.simulator import SimConfig, Simulator
from eye_sim.world import Box, World

LAUNCH = os.path.join(os.path.dirname(__file__), '..', '..', 'eye_bringup', 'launch',
                      'sim.launch.py')


def test_labels_and_default_box():
    boxes = [Box('a', 1.0, 1.0, 0.1, 0.1, label='bottle'), Box('b', 2.0, 1.0, 0.3, 0.3)]
    objects = objects_message(boxes, 12.5)['objects']
    assert [o['label'] for o in objects] == ['bottle', 'box']


def test_message_fields_and_json():
    msg = objects_message([Box('a', 1.2, 0.8, 0.08, 0.08, label='bottle')], 3.0)
    assert msg['frame'] == 'world' and msg['stamp'] == 3.0
    assert json.loads(json.dumps(msg)) == msg
    assert msg['objects'] == [dict(label='bottle', confidence=0.9, x=1.2, y=0.8, z=0.0,
                                   radius=0.04)]


def test_radius_is_half_the_larger_side():
    objects = objects_message([Box('a', 1, 1, 0.3, 0.5), Box('b', 1, 1, 0.6, 0.2)], 0.0)['objects']
    assert [o['radius'] for o in objects] == [0.25, 0.3]


def test_floats_are_rounded_to_three_decimals():
    msg = objects_message([Box('a', 1.23456, 0.98765, 0.1234, 0.1)], 1.23456)
    obj = msg['objects'][0]
    assert (msg['stamp'], obj['x'], obj['y'], obj['radius']) == (1.235, 1.235, 0.988, 0.062)


def test_a_moved_box_moves_in_the_list():
    world = World(3.0, 2.0, [Box('a', 1.0, 1.0, 0.3, 0.3, label='chair')])
    world.move_box('a', 2.0, 1.5)
    obj = objects_message(world.boxes.values(), 0.0)['objects'][0]
    assert (obj['x'], obj['y']) == (2.0, 1.5)


def test_empty_world_gives_an_empty_list():
    assert objects_message([], 0.0)['objects'] == []


def test_search_scenario_has_three_labelled_objects_well_apart():
    cfg = SimConfig.from_dict(SCENARIOS['search'])
    sim = Simulator(cfg)
    assert not sim.world.collides(*cfg.start[:2], cfg.robot.radius)
    boxes = {b.label: b for b in cfg.boxes}
    assert set(boxes) == {'bottle', 'backpack', 'chair'}
    sizes = {k: max(b.w, b.h) for k, b in boxes.items()}
    assert math.isclose(sizes['bottle'], 0.08) and math.isclose(sizes['backpack'], 0.30)
    assert math.isclose(sizes['chair'], 0.45)
    points = [(b.cx, b.cy) for b in boxes.values()]
    for i, p in enumerate(points):
        assert math.dist(p, cfg.start[:2]) >= 0.5
        assert min(p[0], p[1], cfg.arena[0] - p[0], cfg.arena[1] - p[1]) >= 0.5
        for q in points[i + 1:]:
            assert math.dist(p, q) >= 0.5
    assert not sim.world.collides(*cfg.goal, cfg.robot.radius)


def test_existing_scenarios_stay_unlabelled():
    for name, spec in SCENARIOS.items():
        if name != 'search':
            assert all('label' not in b for b in spec['boxes']), name


def test_sim_launch_declares_the_object_search_arguments():
    # The `launch` package is not installed outside ROS, so read the source.
    with open(LAUNCH) as f:
        source = f.read()
    for name, default in (('goal_object', ''), ('auto_goal', 'true')):
        assert re.search(rf"DeclareLaunchArgument\('{name}',\s*default_value='{default}'", source)
    assert "'auto_goal': ParameterValue(LaunchConfiguration('auto_goal'), value_type=bool)" in source
    assert "executable='object_goal_node'" in source
