"""Objects stay on the map until Reachy sees their spot empty (obstacle_memory.py)."""
from dataclasses import dataclass

import numpy as np

from eye_perception.obstacle_memory import ObstacleMemory, in_clear_view

K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]])
SIZE = (1280, 720)


def camera(x=1.0, y=2.0, z=0.44, pitch=0.35):
    """Reachy-like camera at (x, y, z) looking along -y, tipped down by `pitch` rad."""
    forward = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])
    right = np.array([-1.0, 0.0, 0.0])
    down = np.cross(forward, right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, down, forward])
    T[:3, 3] = (x, y, z)
    return T


@dataclass
class Obs:
    xyz: tuple
    width_m: float = 0.08
    depth_m: float = 0.08

    @property
    def contact_xyz(self):
        return (self.xyz[0], self.xyz[1], 0.0)


def phone(x=1.0, y=0.8):
    return Obs((x, y, 0.01), 0.15, 0.08)


def view(robot_xy=None):
    T = camera()
    return lambda obs, others: in_clear_view(obs, others, T, K, SIZE, robot_xy)


def test_the_camera_sees_an_object_in_front_but_not_one_behind_it():
    assert in_clear_view(phone(), [], camera(), K, SIZE)
    assert not in_clear_view(phone(1.0, 2.5), [], camera(), K, SIZE)
    assert not in_clear_view(phone(3.5, 1.8), [], camera(), K, SIZE)     # off the side


def test_the_robot_or_a_nearer_object_in_the_way_hides_it():
    assert not in_clear_view(phone(), [], camera(), K, SIZE, robot_xy=(1.0, 1.3))
    assert in_clear_view(phone(), [], camera(), K, SIZE, robot_xy=(1.6, 1.3))
    assert not in_clear_view(phone(), [Obs((1.02, 1.4, 0.1))], camera(), K, SIZE)
    assert in_clear_view(phone(), [Obs((1.02, 0.4, 0.1))], camera(), K, SIZE)   # behind it


def test_an_object_hidden_by_the_robot_stays_on_the_map():
    memory = ObstacleMemory()
    memory.update(0.0, [phone()], view())
    memory.update(1.0, [phone()], view())
    for t in range(2, 30):                       # the robot parks between Reachy and the phone
        memory.update(float(t), [], view(robot_xy=(1.0, 1.3)), robot_xy=(1.0, 1.3))
    assert len(memory.obstacles()) == 1


def test_an_object_whose_spot_is_seen_empty_is_forgotten_after_five_looks():
    memory = ObstacleMemory(forget_misses=5)
    memory.update(0.0, [phone()], view())
    memory.update(1.0, [phone()], view())
    for t in range(2, 6):
        memory.update(float(t), [], view())
    assert len(memory.obstacles()) == 1          # four empty looks: still there
    memory.update(6.0, [], view())
    assert memory.obstacles() == []


def test_a_missed_detection_between_sightings_does_not_add_up():
    memory = ObstacleMemory(forget_misses=3)
    for t in range(20):                          # seen every other run, like a low-confidence cup
        memory.update(float(t), [phone()] if t % 2 == 0 else [], view())
    assert len(memory.obstacles()) == 1


def test_one_misread_is_dropped_but_an_object_seen_twice_is_kept_out_of_view():
    memory = ObstacleMemory(confirm_window=5.0)
    misread, real = Obs((0.3, 0.3, 0.2)), phone(1.6, 0.6)
    memory.update(0.0, [misread, real], view())
    memory.update(1.0, [real], view())
    hidden = lambda obs, others: False           # noqa: E731  nothing in view: only the confirm rule acts
    for t in range(2, 8):
        memory.update(float(t), [], hidden)
    assert [o.xyz for o in memory.obstacles()] == [real.xyz]


def test_an_object_seen_mid_run_is_added_and_repeat_sightings_are_one_object():
    memory = ObstacleMemory()
    memory.update(0.0, [phone()], view())
    memory.update(1.0, [phone(), Obs((1.5, 1.0, 0.1))], view())
    memory.update(2.0, [phone(1.03, 0.82), Obs((1.48, 1.02, 0.1))], view())
    assert len(memory.obstacles()) == 2
    assert memory.obstacles()[0].xyz[:2] == (1.03, 0.82)   # the latest sighting is kept


def test_yolo_calling_the_robot_something_is_not_remembered():
    memory = ObstacleMemory()
    memory.update(0.0, [Obs((1.0, 1.3, 0.1))], view(), robot_xy=(1.02, 1.31))
    assert memory.obstacles() == []


def test_an_object_the_robot_is_standing_on_was_moved_and_is_forgotten():
    memory = ObstacleMemory()
    memory.update(0.0, [phone(1.30, 1.31)], view())
    memory.update(1.0, [phone(1.30, 1.31)], view())
    memory.update(2.0, [], view(robot_xy=(1.45, 1.47)), robot_xy=(1.45, 1.47))   # 0.22 m away
    assert len(memory.obstacles()) == 1
    memory.update(3.0, [], view(robot_xy=(1.38, 1.40)), robot_xy=(1.38, 1.40))   # 0.11 m away
    assert memory.obstacles() == []
