"""Objects stay on the map 20 s after they were last seen (obstacle_memory.py)."""
from dataclasses import dataclass

from eye_perception.obstacle_memory import ObstacleMemory


@dataclass
class Obs:
    xyz: tuple
    width_m: float = 0.08
    depth_m: float = 0.08


def phone(x=1.0, y=0.8):
    return Obs((x, y, 0.01), 0.15, 0.08)


def seen_twice(memory, *objs):
    memory.update(0.0, list(objs))
    memory.update(1.0, list(objs))


def test_an_object_stays_20_s_after_it_was_last_seen_then_goes():
    memory = ObstacleMemory(hold=20.0)
    seen_twice(memory, phone())
    for t in range(2, 22):                       # hidden by the robot, or just not detected
        memory.update(float(t), [])
    assert len(memory.obstacles()) == 1          # 20 s after the last sighting at t = 1
    memory.update(21.5, [])
    assert memory.obstacles() == []


def test_seeing_it_again_starts_the_20_s_over():
    memory = ObstacleMemory(hold=20.0)
    seen_twice(memory, phone())
    memory.update(15.0, [phone()])
    memory.update(34.0, [])
    assert len(memory.obstacles()) == 1


def test_one_misread_is_dropped_but_an_object_seen_twice_is_kept():
    memory = ObstacleMemory(confirm_window=5.0)
    misread, real = Obs((0.3, 0.3, 0.2)), phone(1.6, 0.6)
    memory.update(0.0, [misread, real])
    memory.update(1.0, [real])
    for t in range(2, 8):
        memory.update(float(t), [])
    assert [o.xyz for o in memory.obstacles()] == [real.xyz]


def test_an_object_seen_mid_run_is_added_and_repeat_sightings_are_one_object():
    memory = ObstacleMemory()
    memory.update(0.0, [phone()])
    memory.update(1.0, [phone(), Obs((1.5, 1.0, 0.1))])
    memory.update(2.0, [phone(1.03, 0.82), Obs((1.48, 1.02, 0.1))])
    assert len(memory.obstacles()) == 2
    assert memory.obstacles()[0].xyz[:2] == (1.03, 0.82)   # the latest sighting is kept


def test_yolo_calling_the_robot_something_is_not_remembered():
    memory = ObstacleMemory()
    memory.update(0.0, [Obs((1.0, 1.3, 0.1))], robot_xy=(1.02, 1.31))
    assert memory.obstacles() == []


def test_an_object_the_robot_is_standing_on_was_moved_and_is_forgotten():
    memory = ObstacleMemory()
    seen_twice(memory, phone(1.30, 1.31))
    memory.update(2.0, [], robot_xy=(1.45, 1.47))          # 0.22 m away
    assert len(memory.obstacles()) == 1
    memory.update(3.0, [], robot_xy=(1.38, 1.40))          # 0.11 m away
    assert memory.obstacles() == []
