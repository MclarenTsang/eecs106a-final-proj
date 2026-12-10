""""Go to the red box": the mission node and the real planner node, wired by hand, no ROS.

The arena is 3 x 2 m. Box 21 ("red box", 30 x 15 cm) stands across the robot's line, so the old
approach point, 0.30 m from its centre toward the robot, is inside the planner's blocked zone.
"""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import fake_ros
from eye_mission.mission import APPROACH, State
from eye_planning.costmap import FREE, OCCUPIED, Grid, fill_polygon

NS = 1_000_000_000
RES = 0.025
ROBOT = (0.4, 1.0, 0.0)
BOX = (1.5, 1.0)
FOOTPRINT = [[1.35, 0.925], [1.65, 0.925], [1.65, 1.075], [1.35, 1.075]]


def seen(stamp, **changes):
    box = dict(id=21, name='red box', aliases=[], x=BOX[0], y=BOX[1], yaw=0.0, w=0.30, h=0.15,
               stamp=stamp, footprint=FOOTPRINT)
    box.update(changes)
    return fake_ros.String(data=json.dumps([box]))


def eye_grid():
    data = np.full((int(2.0 / RES), int(3.0 / RES)), FREE, dtype=np.int8)
    data[fill_polygon(Grid(data, RES), FOOTPRINT)] = OCCUPIED
    return fake_ros.grid(data, RES)


class Rig:
    """Mission node (memory only, live topics) and planner node, with one settable clock."""

    def __init__(self, monkeypatch, planner=True):
        mod = fake_ros.load('eye_mission.rehearsal_node', monkeypatch,
                            {'goal_topic': '/goal', 'plan_topic': '/plan'})
        self.node = mod.RehearsalNode()
        self.now = 10 * NS
        self.node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(
            nanoseconds=self.now,
            to_msg=lambda: SimpleNamespace(sec=self.now // NS, nanosec=self.now % NS)))
        self.tick = self.node.timers[0]
        self.planner = None
        if planner:
            self.planner = fake_ros.load('eye_planning.planner_node', monkeypatch).PlannerNode()
            self.planner.subs['/eye/obstacle_grid'](eye_grid())
        self.node.subs['/eye/obstacle_grid'](eye_grid())
        self.at = ROBOT
        self.pose(ROBOT)
        self.node.subs['/eye/seen_objects'](seen(self.now / NS))

    def pose(self, xyyaw):
        state = fake_ros.stamped(fake_ros.odometry(*xyyaw), self.now / NS)
        state.header.frame_id = 'world'
        self.node.subs['/state'](state)
        if self.planner is not None:
            self.planner.subs['/state'](state)

    def relay(self):
        """Deliver what each node published since the last relay to the other one."""
        if self.planner is None:
            return
        for topic, src, dst in (('/eye/target_footprint', self.node, self.planner),
                                ('/goal', self.node, self.planner),
                                ('/costmap', self.planner, self.node),
                                ('/plan', self.planner, self.node)):
            pub = src.pubs.get(topic)
            done = getattr(pub, 'relayed', 0) if pub else 0
            for msg in (pub.sent[done:] if pub else []):
                dst.subs[topic](msg)
            if pub:
                pub.relayed = len(pub.sent)

    def say(self, text):
        self.node.subs['/eye/voice_transcript'](fake_ros.String(data=text))
        self.relay()

    def run(self, seconds=0.0):
        self.now += int(seconds * NS)
        self.pose(self.at)
        self.tick()
        self.relay()

    @property
    def goal(self):
        last = self.node.pubs['/goal'].last
        return None if last is None else (last.pose.position.x, last.pose.position.y)

    @property
    def reports(self):
        return [m.data for m in self.node.pubs['/eye/voice_report'].sent]


def blocked_by_planner(rig, xy):
    ix, iy = Grid(rig.planner.memory, RES).to_cell(*xy)
    return bool(rig.planner.blocked[iy, ix])


def test_go_to_a_seen_box_plans_around_it_to_a_reachable_spot(monkeypatch):
    rig = Rig(monkeypatch)
    rig.say('go to the red box')
    assert rig.node.pubs['/eye/target_footprint'].last is not None      # sent before choosing
    rig.run()
    assert rig.node.mission.state is State.DRIVE                        # no turn, no scan
    old_rule = (BOX[0] - APPROACH, BOX[1])
    assert blocked_by_planner(rig, old_rule)                            # why the chooser exists
    assert rig.goal is not None and not blocked_by_planner(rig, rig.goal)
    route = [(p.pose.position.x, p.pose.position.y) for p in rig.planner.pubs['/plan'].last.poses]
    assert route and math.dist(route[-1], rig.goal) < 1e-9
    box = np.array(FOOTPRINT)
    inside = [(box[:, 0].min() <= x <= box[:, 0].max() and box[:, 1].min() <= y <= box[:, 1].max())
              for x, y in route]
    assert not any(inside)
    assert rig.reports == []


def test_arrival_is_confirmed_by_the_tag_still_in_view(monkeypatch):
    rig = Rig(monkeypatch)
    rig.say('go to the red box')
    rig.run()
    rig.at = (*rig.goal, 0.0)                                          # the robot drove there
    rig.run(0.1)
    assert rig.node.mission.state is State.CONFIRM
    rig.node.subs['/eye/seen_objects'](seen(rig.now / NS))               # tag seen, unmoved
    rig.run(0.1)
    assert rig.reports == ['I am at the red box.']


def test_without_the_planner_it_falls_back_after_waiting(monkeypatch):
    rig = Rig(monkeypatch, planner=False)
    rig.say('go to the red box')
    rig.run(0.5)
    assert rig.node.mission.state is State.IDLE                          # still waiting
    rig.run(0.6)
    assert rig.node.mission.state is State.DRIVE
    assert math.dist(rig.goal, BOX) == pytest.approx(APPROACH)          # no costmap: old rule


def test_unseen_object_and_listing_what_was_seen(monkeypatch):
    rig = Rig(monkeypatch)
    rig.say('go to the white shoe')
    rig.say('What have you seen?')
    assert rig.reports == ['I have not seen the white shoe yet.', 'I have seen the red box.']
    assert rig.node.mission.state is State.IDLE and rig.goal is None


def test_two_boxes_with_the_same_name_ask_which(monkeypatch):
    rig = Rig(monkeypatch)
    rig.node.subs['/eye/seen_objects'](seen(rig.now / NS, id=22, x=2.5))
    rig.say('go to the red box')
    assert rig.reports == ['I have seen more than one red box. Please name one, like box 20.']
    rig.say('go to box 22')
    rig.run()
    assert rig.node.mission.state is State.DRIVE and rig.goal[0] > 2.0
