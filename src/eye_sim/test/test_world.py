import math

import numpy as np

from eye_sim.world import Box, World


def test_raycast_hits_walls_at_known_distance():
    world = World(3.0, 2.0)
    ranges = world.raycast((1.0, 0.5), [0.0, math.pi / 2, math.pi, -math.pi / 2], 10.0)
    assert np.allclose(ranges, [2.0, 1.5, 1.0, 0.5])


def test_raycast_hits_box_before_wall_and_respects_max_range():
    world = World(3.0, 2.0, [Box('b', 2.0, 1.0, 0.4, 0.4)])
    assert np.isclose(world.raycast((1.0, 1.0), [0.0], 10.0)[0], 0.8)
    assert np.isinf(world.raycast((1.0, 1.0), [0.0], 0.5)[0])


def test_no_walls_means_no_return():
    world = World(3.0, 2.0, walls=False)
    assert np.isinf(world.raycast((1.0, 1.0), [0.3], 3.5)[0])


def test_collides_with_box_and_wall():
    world = World(3.0, 2.0, [Box('b', 1.5, 1.0, 0.4, 0.4)])
    assert world.collides(1.2, 1.0, 0.105)       # 0.1 m from the box face
    assert not world.collides(1.0, 1.0, 0.105)
    assert world.collides(0.05, 1.0, 0.105)      # against the wall


def test_low_camera_cannot_see_over_a_box_but_a_high_one_can():
    world = World(3.0, 2.0, [Box('b', 1.5, 0.5, 0.4, 0.2, height=0.30)])
    target = [1.5, 1.0]                          # on the floor, 0.4 m behind the box
    assert not world.sight_clear((1.5, -0.6), 0.25, target)[0]
    assert world.sight_clear((1.5, -0.6), 1.50, target)[0]
    assert world.sight_clear((1.5, -0.6), 0.25, [0.5, 1.0])[0]   # off to the side: clear
