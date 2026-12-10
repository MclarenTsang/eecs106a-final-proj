"""tools/field_map_demo.py: the simulator replayed into the web page's server. No sockets, no real
sleeping: a fake server records what is published and a fake clock advances when the demo sleeps."""
import math

import cv2
import numpy as np
import pytest

import field_map_demo
import run_sim
from field_map_demo import Selection, in_view, simulated_objects

PNG_MAGIC = b'\x89PNG'


class FakeServer:
    def __init__(self, on_set_map=None):
        self.maps, self.camera, self.stopped = [], 'unset', False
        self.on_set_map = on_set_map
        self.port = 8770

    def set_map(self, png, state):
        self.maps.append((png, state))
        if self.on_set_map:
            self.on_set_map(len(self.maps))

    def set_camera(self, jpeg):
        self.camera = jpeg

    def start(self):
        pass

    def stop(self):
        self.stopped = True


class FakeClock:
    """The demo's sleep moves this clock instead of waiting."""

    def __init__(self):
        self.now = 100.0
        self.slept = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept += seconds
        self.now += seconds


@pytest.fixture(scope='module')
def rec():
    return run_sim.run('hidden_box', seed=0, record=True)['recording']


@pytest.fixture(scope='module')
def one_pass(rec):
    """One pass at 10x with a search typed after the third picture."""
    selection, clock = Selection(), FakeClock()
    server = FakeServer(lambda n: selection.set('box') if n == 3 else None)
    field_map_demo.run(rec, server, speed=10.0, once=True, sleep=clock.sleep, clock=clock,
                       selection=selection, hold=1.0)
    return server, clock


# the field-of-view test -----------------------------------------------------------------------

HALF = math.radians(30)


@pytest.mark.parametrize('camera, point, expected', [
    ((0, 0, 0), (1, 0), True),                                       # straight ahead
    ((0, 0, 0), (1, math.tan(math.radians(29))), True),              # just inside, left edge
    ((0, 0, 0), (1, math.tan(math.radians(31))), False),             # just outside, left edge
    ((0, 0, 0), (1, -math.tan(math.radians(29))), True),             # just inside, right edge
    ((0, 0, 0), (1, -math.tan(math.radians(31))), False),            # just outside, right edge
    ((0, 0, 0), (-1, 0), False),                                     # behind the camera
    ((0, 0, 0), (-1, 0.1), False),
    ((0, 0, 0), (100, 0), True),                                     # any range
    ((0, 0, 0), (0, 0), False),                                      # the camera's own spot
    ((1, 2, math.pi / 2), (1, 5), True),                             # looking along +y
    ((1, 2, math.pi / 2), (3, 2), False),
    ((0, 0, math.pi), (-1, 0.1), True),                              # the angle wraps at +-pi
    ((0, 0, math.pi), (-1, -0.1), True),
    ((0, 0, 3 * math.pi), (-1, 0.1), True),                          # a yaw beyond one turn
    ((0, 0, -math.pi / 2), (0.1, -1), True),
])
def test_in_view_has_its_edges_at_the_half_angle(camera, point, expected):
    assert in_view(camera, HALF, *point) is expected


def test_simulated_objects_are_the_visible_boxes_in_view():
    boxes = [dict(name='a', cx=1.0, cy=0.0, w=0.3, h=0.5),
             dict(name='ghost', cx=2.0, cy=0.0, w=0.3, h=0.4, visible=False),
             dict(name='behind', cx=-1.0, cy=0.0, w=0.3, h=0.3, visible=True)]
    found = simulated_objects(boxes, (0.0, 0.0, 0.0), HALF)
    assert found == [dict(label='box', confidence=0.9, x=1.0, y=0.0, width=0.3, depth=0.5)]
    assert simulated_objects(boxes, None, HALF) == []
    named = [dict(name='b', cx=1.0, cy=0.0, w=0.1, h=0.1, label='bottle'),
             dict(name='c', cx=1.2, cy=0.0, w=0.1, h=0.1, label='')]
    assert [o['label'] for o in simulated_objects(named, (0.0, 0.0, 0.0), HALF)] == ['bottle', 'box']
    assert simulated_objects(boxes, (0.0, 0.0, None), HALF) == []


# a pass over the scenario ---------------------------------------------------------------------

def test_a_pass_publishes_pictures_with_simulated_states(one_pass):
    server, _ = one_pass
    assert len(server.maps) >= 5
    for png, state in server.maps:
        assert png[:4] == PNG_MAGIC
        assert state['simulated'] is True
    image = cv2.imdecode(np.frombuffer(server.maps[-1][0], np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape[1] > 1000
    times = [state['time'] for _, state in server.maps]
    assert times == sorted(times) and times[-1] - times[0] > 20      # the whole 23 s run


def test_the_replay_follows_the_wall_clock_at_the_given_speed(one_pass):
    _, clock = one_pass
    # 23 s of recording at 10x is about 2.3 s of waiting, then the 1 s hold
    assert 3.0 <= clock.slept <= 3.8


def test_a_box_in_view_is_listed_as_a_detection(one_pass):
    server, _ = one_pass
    listed = [o for _, state in server.maps for o in state['objects']]
    assert listed
    for o in listed:
        assert o['label'] == 'box' and o['confidence'] == 0.9
        assert o['width'] > 0 and o['depth'] > 0
    # the box at (1.5, 0.5) is straight ahead of Reachy at the start
    assert any(math.isclose(o['x'], 1.5) and math.isclose(o['y'], 0.5) for o in listed)


def test_a_selection_made_through_the_callback_shows_in_later_states(one_pass):
    server, _ = one_pass
    states = [state for _, state in server.maps]
    assert [s['selected'] for s in states[:3]] == ['', '', '']
    assert all(s['selected'] == 'box' for s in states[3:])
    assert all(o['selected'] for s in states[3:] for o in s['objects'])
    assert not any(o['selected'] for s in states[:3] for o in s['objects'])


def test_it_starts_again_with_a_fresh_map_unless_once(rec):
    clock = FakeClock()
    stop = type('Stop', (Exception,), {})

    def after_two_passes(count):
        times = [state['time'] for _, state in server.maps]
        if any(b < a for a, b in zip(times, times[1:])):
            raise stop

    server = FakeServer(after_two_passes)
    with pytest.raises(stop):
        field_map_demo.run(rec, server, speed=200.0, once=False, sleep=clock.sleep, clock=clock,
                           hold=0.1)
    times = [state['time'] for _, state in server.maps]
    assert any(b < a for a, b in zip(times, times[1:]))             # the second pass began


# the command line -----------------------------------------------------------------------------

def test_a_taken_port_is_one_line_and_status_1(monkeypatch, capsys):
    class Taken(FakeServer):
        def __init__(self, host, port, on_select=None):
            super().__init__()

        def start(self):
            raise OSError(98, 'Address already in use')

    def no_simulation(*args, **kwargs):
        raise AssertionError('the simulation should not start')

    monkeypatch.setattr(field_map_demo, 'MapServer', Taken)
    monkeypatch.setattr(run_sim, 'run', no_simulation)
    assert field_map_demo.main(['--scenario', 'hidden_box', '--port', '8770']) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and '8770' in err


def test_a_real_server_on_a_taken_port_gives_status_1(monkeypatch, capsys):
    from eye_bringup.field_map_web import MapServer

    def no_replay(*args, **kwargs):          # a second listener would otherwise run for ever
        raise AssertionError('the port was not taken')

    monkeypatch.setattr(field_map_demo, 'run', no_replay)
    first = MapServer(port=0)
    first.start()
    try:
        assert field_map_demo.main(['--scenario', 'hidden_box', '--port', str(first.port)]) == 1
    finally:
        first.stop()
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_main_wires_the_server_the_camera_image_and_ctrl_c(monkeypatch, rec, tmp_path, capsys):
    made = []

    def make(host, port, on_select=None):
        made.append(server := FakeServer())
        server.host, server.on_select = host, on_select
        return server

    calls = []

    def interrupted(rec_, server, speed, once, selection=None, **kwargs):
        calls.append((rec_, speed, once, selection))
        raise KeyboardInterrupt

    photo = tmp_path / 'photo.png'
    cv2.imwrite(str(photo), np.full((48, 64, 3), 90, np.uint8))
    monkeypatch.setattr(field_map_demo, 'MapServer', make)
    monkeypatch.setattr(run_sim, 'run', lambda *a, **k: dict(recording=rec))
    monkeypatch.setattr(field_map_demo, 'run', interrupted)

    assert field_map_demo.main(['--scenario', 'hidden_box', '--speed', '2', '--once',
                                '--camera-image', str(photo)]) == 0
    server = made[0]
    assert server.stopped and server.camera[:2] == b'\xff\xd8'      # a JPEG
    assert calls == [(rec, 2.0, True, calls[0][3])]
    server.on_select('box')                                         # the page's search bar
    assert calls[0][3].get() == 'box'
    out = capsys.readouterr()
    assert 'field map demo: open http://127.0.0.1:8770/  (Ctrl+C to stop)' in out.out
    assert 'Traceback' not in out.err


def test_without_a_camera_image_none_is_ever_set(monkeypatch, rec):
    server = FakeServer()
    monkeypatch.setattr(field_map_demo, 'MapServer', lambda *a, **k: server)
    monkeypatch.setattr(run_sim, 'run', lambda *a, **k: dict(recording=rec))
    monkeypatch.setattr(field_map_demo, 'run', lambda *a, **k: None)
    assert field_map_demo.main(['--scenario', 'hidden_box']) == 0
    assert server.camera == 'unset'


def test_an_unreadable_camera_image_is_status_1(tmp_path, capsys):
    assert field_map_demo.main(['--scenario', 'hidden_box', '--camera-image',
                                str(tmp_path / 'missing.jpg')]) == 1
    assert 'cannot read' in capsys.readouterr().err
