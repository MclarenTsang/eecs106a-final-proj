"""sim_node's /eye/seen_objects: the boxes the simulated eye maps, by their scenario names."""
import sys
from types import SimpleNamespace

import numpy as np

import fake_ros
from eye_mission.object_memory import ObjectMemory
from eye_sim.world import Box


def seen_boxes(monkeypatch):
    monkeypatch.setitem(sys.modules, 'rclpy.duration', SimpleNamespace(Duration=object))
    for name, mod_ in fake_ros._modules({}).items():
        monkeypatch.setitem(sys.modules, name, mod_)
    monkeypatch.setitem(sys.modules, 'rclpy.qos', SimpleNamespace(
        DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1), QoSProfile=object,
        qos_profile_sensor_data='sensor_data'))
    monkeypatch.setitem(sys.modules, 'tf2_ros', SimpleNamespace(
        StaticTransformBroadcaster=object, TransformBroadcaster=object))
    monkeypatch.setitem(sys.modules, 'geometry_msgs.msg', SimpleNamespace(
        PointStamped=object, PoseStamped=object, PoseWithCovarianceStamped=object,
        TransformStamped=object, Twist=object))
    monkeypatch.delitem(sys.modules, 'eye_sim.sim_node', raising=False)
    import eye_sim.sim_node as sim_node
    monkeypatch.delitem(sys.modules, 'eye_sim.sim_node')
    return sim_node.seen_boxes


def test_only_boxes_the_grid_marks_are_announced(monkeypatch):
    seen = seen_boxes(monkeypatch)
    res = 0.05
    data = np.zeros((40, 60), dtype=np.int8)
    data[int(1.0 / res), int(1.5 / res)] = 100                  # b2's centre is mapped
    grid = SimpleNamespace(data=data, resolution=res, origin=(0.0, 0.0))
    boxes = [Box(name='b1', cx=0.5, cy=0.5, w=0.3, h=0.3),      # in the arena, not mapped
             Box(name='b2', cx=1.5, cy=1.0, w=0.4, h=0.2),
             Box(name='ghost', cx=1.5, cy=1.0, w=0.1, h=0.1, visible=False)]
    objects = seen(boxes, grid, 12.5)
    assert [o['name'] for o in objects] == ['b2']
    b2 = objects[0]
    assert (b2['x'], b2['y'], b2['stamp']) == (1.5, 1.0, 12.5)
    assert b2['footprint'][0] == [1.3, 0.9] and b2['footprint'][2] == [1.7, 1.1]

    memory = ObjectMemory()
    assert memory.update_tagged(objects) == 1
    assert memory.lookup('box b2', 13.0)[1].xy == (1.5, 1.0)
