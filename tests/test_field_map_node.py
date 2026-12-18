"""field_map_node's wiring, with a fake rclpy (tests/fake_ros.py). No ROS needed."""
import json
import math
import os
import socket
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

import fake_ros

TAGS = os.path.join(os.path.dirname(__file__), '..', 'src', 'eye_perception', 'config', 'tags.yaml')
RES = 0.025


class String:
    """std_msgs/String: fake_ros has no String yet."""

    def __init__(self, data=''):
        self.data = data


def make_node(monkeypatch, tmp_path, server=None, **params):
    """The node on fake ROS; `server` stands in for field_map_web.MapServer."""
    params = {'output_dir': str(tmp_path / 'field_map'), **params}
    real_modules = fake_ros._modules

    def modules(given):
        mods = real_modules(given)
        mods['std_msgs.msg'] = fake_ros.Msg(Empty=fake_ros.Empty, Float64=fake_ros.Float64,
                                             String=String)
        return mods

    monkeypatch.setattr(fake_ros, '_modules', modules)
    mod = fake_ros.load('eye_bringup.field_map_node', monkeypatch, params=params)
    if server is not None:
        monkeypatch.setattr(mod, 'MapServer', server)
    return mod, mod.FieldMapNode()


class FakeServer:
    """Records what the node gives a MapServer. `fail` makes start() raise like a taken port."""
    made = []
    fail = False

    def __init__(self, host='127.0.0.1', port=8770, on_select=None, on_drive=None, on_reset=None, on_navigate=None):
        self.host, self.port, self.on_select, self.on_drive = host, port, on_select, on_drive
        self.on_navigate = on_navigate
        self.on_reset = on_reset
        self.maps, self.cameras = [], []
        self.started = self.stopped = False
        FakeServer.made.append(self)

    def start(self):
        if FakeServer.fail:
            raise OSError('address already in use')
        self.started = True

    def stop(self):
        self.stopped = True

    def set_map(self, png, state):
        self.maps.append((png, state))

    def set_camera(self, jpeg):
        self.cameras.append(jpeg)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(FakeServer, 'made', [])
    monkeypatch.setattr(FakeServer, 'fail', False)
    return FakeServer


def clock(node, t=0.0):
    """Take over the node's clock; `now[0] = 3.0` moves it."""
    now = [t]
    node.now = lambda: now[0]
    return now


def objects_msg(*items):
    return String(json.dumps(list(items)))


def seen(node, now):
    return [o['label'] for o in node.map.state(now)['objects']]


def camera_pose(x, y, yaw):
    msg = fake_ros.PoseStamped()
    msg.pose.position.x, msg.pose.position.y = x, y
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return msg


def fix(x, y, yaw):
    msg = fake_ros.PoseWithCovarianceStamped()
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return msg


def wall_scan(origin_x=1.0, stamp=1.0):
    angles = np.radians(np.arange(360))
    ranges = np.full(360, np.inf)
    ahead = np.cos(angles) > 0.5
    ranges[ahead] = (2.5 - origin_x) / np.cos(angles[ahead])  # a wall at x = 2.5
    return fake_ros.stamped(fake_ros.scan(ranges), stamp)


def test_it_writes_the_page_on_start_and_the_picture_on_the_timer(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    page = tmp_path / 'field_map' / 'index.html'
    assert 'map.png' in page.read_text(encoding='utf-8')
    assert any('index.html' in text for _, text in node.logger.lines)
    assert not (tmp_path / 'field_map' / 'map.png').exists()
    node.timers[0]()
    image = cv2.imread(str(tmp_path / 'field_map' / 'map.png'))
    assert image is not None and image.shape[1] > image.shape[0]
    assert not node.pubs                                       # it only listens


def test_every_input_reaches_the_map(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path, show_camera=True)
    assert set(node.subs) == {'/state', '/odom', '/scan', '/battery_state', '/eye/obstacle_grid', '/eye/robot_fix',
                              '/eye/camera_pose', '/plan', '/goal', '/sim/ground_truth',
                              '/eye/objects', '/eye/goal_status', '/eye/reset',
                              '/image_raw'}
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0.0, 0.0, 0.0), 1.0))
    node.subs['/state'](fake_ros.stamped(fake_ros.odometry(1.0, 0.75, 0.0), 1.0))
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0.1, 0.0, 0.0), 1.1))
    node.subs['/state'](fake_ros.stamped(fake_ros.odometry(1.1, 0.75, 0.0), 1.1))
    node.subs['/scan'](wall_scan(1.0, 1.0))                    # one scan does not mark a cell: two do
    node.subs['/scan'](wall_scan(1.1, 1.1))                    # the same wall, seen from where the robot is by then
    grid = np.zeros((60, 80), dtype=np.int8)
    grid[10, 20] = 100
    node.subs['/eye/obstacle_grid'](fake_ros.grid(grid, RES))
    node.subs['/eye/robot_fix'](fix(1.0, 0.75, 0.0))
    node.subs['/eye/camera_pose'](camera_pose(1.5, -0.6, math.pi / 2))
    node.subs['/plan'](fake_ros.path([(1.1, 0.75), (1.8, 1.2)]))
    node.subs['/goal'](fake_ros.goal(1.8, 1.2))
    node.subs['/sim/ground_truth'](fake_ros.odometry(1.1, 0.76, 0.0))
    node.subs['/image_raw'](fake_ros.image(np.full((72, 128, 3), 120, np.uint8), 1.0))
    node.timers[0]()

    fm = node.map
    assert np.allclose(fm.pose, (1.1, 0.75, 0.0))
    assert len(fm.ekf_trail) == 2 and len(fm.odom_trail) == 2 and len(fm.truth_trail) == 1
    assert fm.lidar.occupied().any()                           # the scans were mapped at /state
    assert fm.latest is not None and fm.latest[10, 20] == 100
    assert len(fm.fixes) == 1
    assert fm.camera[1:3] == (1.5, -0.6) and abs(fm.camera[3] - math.pi / 2) < 1e-9
    assert len(fm.plan) == 2 and fm.goal == (1.8, 1.2)
    assert fm.image is not None and fm.image[1].shape == (180, 320, 3)
    assert (tmp_path / 'field_map' / 'map.png').exists()


def test_the_camera_picture_is_only_subscribed_to_when_asked_for(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    assert '/image_raw' not in node.subs                       # no 720p frame is ever decoded
    assert len(node.subs) == 13                                # 12 + /battery_state
    _, node = make_node(monkeypatch, tmp_path, show_camera=True)
    assert '/image_raw' in node.subs


def test_the_default_margin_leaves_room_for_the_camera_outside_the_arena(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    assert node.map.pad * RES == pytest.approx(1.5)
    _, node = make_node(monkeypatch, tmp_path, margin=0.5)
    assert node.map.pad * RES == pytest.approx(0.5)


def test_the_camera_uses_the_nodes_own_clock_not_message_stamps(monkeypatch, tmp_path):
    mod, node = make_node(monkeypatch, tmp_path)
    msg = fake_ros.stamped(camera_pose(1.5, -0.6, 0.0), 1.7e9)       # a stamp from another machine
    node.subs['/eye/camera_pose'](msg)
    assert 0.0 <= node.map.camera[0] < 5.0


def test_a_goal_in_another_frame_clears_the_goal(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    node.subs['/goal'](fake_ros.goal(1.0, 1.0))
    assert node.map.goal == (1.0, 1.0)
    other = fake_ros.goal(1.0, 1.0)
    other.header.frame_id = 'map'
    node.subs['/goal'](other)
    assert node.map.goal is None


def test_pictures_are_decoded_for_bgr8_and_rgb8_only(monkeypatch, tmp_path):
    mod, node = make_node(monkeypatch, tmp_path, show_camera=True)
    red_bgr = np.zeros((10, 20, 3), np.uint8)
    red_bgr[..., 2] = 255
    node.subs['/image_raw'](fake_ros.image(red_bgr, 1.0, encoding='bgr8'))
    assert node.map.image[1][0, 0].tolist() == [0, 0, 255]
    rgb = mod.decode_image(fake_ros.image(red_bgr, 1.0, encoding='rgb8'))
    assert rgb[0, 0].tolist() == [255, 0, 0]                   # rgb8 turned into bgr
    assert mod.decode_image(fake_ros.image(red_bgr[..., 0], 1.0, encoding='mono8')) is None
    raw = fake_ros.image(red_bgr, 1.0)
    raw.data = bytes(red_bgr.tobytes())                        # as a real message carries it
    assert mod.decode_image(raw)[0, 0].tolist() == [0, 0, 255]
    raw.data = raw.data[:-5]
    assert mod.decode_image(raw) is None


def test_a_malformed_picture_is_dropped_not_raised(monkeypatch, tmp_path):
    mod, node = make_node(monkeypatch, tmp_path, show_camera=True)
    frame = np.zeros((10, 20, 3), np.uint8)
    narrow = fake_ros.image(frame, 1.0)
    narrow.step = 20 * 3 - 4                                   # a row shorter than width*3
    narrow.data = bytes(frame.tobytes())
    assert mod.decode_image(narrow) is None
    short = fake_ros.image(frame, 1.0)
    short.step = 20 * 3
    short.data = bytes(frame.tobytes())[:-1]
    assert mod.decode_image(short) is None
    node.subs['/image_raw'](narrow)                            # the callback does not raise
    node.subs['/image_raw'](short)
    assert node.map.image is None


def test_the_anchor_tags_are_marked_when_a_tags_file_is_given(monkeypatch, tmp_path):
    pytest.importorskip('yaml')
    try:
        import eye_perception.tag_pipeline  # noqa: F401
    except ImportError as exc:
        pytest.skip(f'tag pipeline needs more than is installed: {exc}')
    _, node = make_node(monkeypatch, tmp_path, tags_file=TAGS)
    ids = sorted(tag_id for tag_id, _, _ in node.map.anchors)
    assert ids == [10, 11, 12, 13]
    assert (3.0, 2.0) in [(x, y) for _, x, y in node.map.anchors]


def test_an_unwritable_picture_is_retried_not_fatal(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    (tmp_path / 'field_map' / 'map.png.tmp.png').mkdir()      # in the way: cannot be written
    node.timers[0]()
    assert any(level == 'warn' for level, _ in node.logger.lines)


def test_a_picture_that_cannot_be_drawn_is_a_throttled_warning_not_a_crash(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)

    def broken(now, thumbnail=True):
        raise ValueError('bad value')

    node.map.render = broken
    node.timers[0]()                                           # no exception
    node.timers[0]()
    assert [level for level, _ in node.logger.lines].count('warning') == 2     # throttling is rclpy's
    assert 'bad value' in node.logger.lines[-1][1]
    assert not (tmp_path / 'field_map' / 'map.png').exists()


def test_a_non_finite_pose_from_a_topic_does_not_stop_the_picture(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    node.subs['/state'](fake_ros.stamped(fake_ros.odometry(math.nan, 0.75, 0.0), 1.0))
    node.subs['/eye/camera_pose'](camera_pose(math.inf, 0.0, 0.0))
    node.subs['/eye/robot_fix'](fix(math.nan, 0.0, 0.0))
    assert node.map.pose is None and node.map.camera is None and not node.map.fixes
    node.timers[0]()
    assert (tmp_path / 'field_map' / 'map.png').exists()


def test_a_grid_whose_data_does_not_match_its_size_is_ignored(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    msg = fake_ros.grid(np.zeros((60, 80), np.int8), RES)
    msg.data = msg.data[:-7]
    node.subs['/eye/obstacle_grid'](msg)                       # does not raise
    assert node.map.latest is None
    assert any(level == 'warning' and 'ignoring' in text for level, text in node.logger.lines)
    node.subs['/eye/obstacle_grid'](fake_ros.grid(np.zeros((60, 80), np.int8), RES))
    assert node.map.latest is not None


def test_a_grid_that_does_not_fit_the_map_is_warned_about_with_the_reason(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    node.subs['/eye/obstacle_grid'](fake_ros.grid(np.zeros((30, 40), np.int8), 0.05))
    assert node.map.latest is None
    level, text = node.logger.lines[-1]
    assert level == 'warning' and 'Reachy layer is missing' in text and '0.05' in text
    count = len(node.logger.lines)
    node.subs['/eye/obstacle_grid'](fake_ros.grid(np.zeros((60, 80), np.int8), RES))
    assert node.map.latest is not None and len(node.logger.lines) == count


def test_detected_objects_reach_the_map(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    clock(node, 1.0)
    assert '/eye/obstacles' not in node.subs                   # only /eye/objects is drawn
    node.subs['/eye/objects'](objects_msg({'label': 'bottle', 'x': 1.2, 'y': 0.45,
                                           'confidence': 0.82}))
    assert seen(node, 1.0) == ['bottle']
    obj = node.map.state(1.0)['objects'][0]
    assert (obj['x'], obj['y'], obj['confidence']) == (1.2, 0.45, 0.82)


def test_an_empty_or_broken_objects_message_does_not_stop_the_node(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path)
    clock(node)
    node.subs['/eye/objects'](String('not json'))
    node.subs['/eye/objects'](objects_msg())
    assert seen(node, 0.0) == []


def test_the_camera_picture_is_subscribed_to_for_the_web_page_too(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    assert '/image_raw' in node.subs
    _, node = make_node(monkeypatch, tmp_path, server=server)           # port 0, show_camera off
    assert '/image_raw' not in node.subs
    assert len(server.made) == 1                                        # port 0: no server at all


def test_camera_pictures_closer_than_the_throttle_are_skipped(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path, show_camera=True)
    now = clock(node, 10.0)
    frame = np.full((72, 128, 3), 120, np.uint8)
    node.subs['/image_raw'](fake_ros.image(frame))
    assert node.map.image[0] == 10.0
    now[0] = 10.05
    node.subs['/image_raw'](fake_ros.image(frame))
    assert node.map.image[0] == 10.0                                    # too soon: not decoded
    now[0] = 10.2
    node.subs['/image_raw'](fake_ros.image(frame))
    assert node.map.image[0] == 10.2


def test_the_server_gets_the_map_and_state_on_every_tick(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    srv, = server.made
    assert srv.started and (srv.host, srv.port) == ('127.0.0.1', 8770)
    assert any('http://127.0.0.1:8770/' in text for _, text in node.logger.lines)
    now = clock(node, 4.0)
    node.timers[0]()
    png, state = srv.maps[-1]
    assert png[:4] == b'\x89PNG' and state['time'] == 4.0
    assert (tmp_path / 'field_map' / 'map.png').exists()               # the file still works
    now[0] = 4.5
    node.timers[0]()
    assert len(srv.maps) == 2 and srv.maps[-1][1]['time'] == 4.5
    assert not srv.cameras                                              # no picture yet
    node.close()
    assert srv.stopped


def test_a_server_on_all_interfaces_is_announced_as_localhost(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8771, host='0.0.0.0')
    assert server.made[0].host == '0.0.0.0'
    assert any('field map: open http://127.0.0.1:8771/' in text for _, text in node.logger.lines)


def test_drive_on_a_non_loopback_host_is_warned_about(monkeypatch, tmp_path, server):
    def warnings(**params):
        _, node = make_node(monkeypatch, tmp_path, server=server, port=8770, **params)
        return [text for level, text in node.logger.lines if level == 'warning']

    (text,) = warnings(drive=True, host='0.0.0.0')
    assert 'anyone' in text and 'drive the robot' in text and '127.0.0.1' in text
    assert warnings(drive=True) == []                                   # default host: loopback
    assert warnings(drive=True, host='localhost') == []
    assert warnings(drive=True, host='::1') == []
    assert warnings(drive=False, host='0.0.0.0') == []                  # nothing to drive


def test_the_camera_picture_goes_to_the_server_until_it_is_stale(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    srv, = server.made
    now = clock(node, 1.0)
    node.subs['/image_raw'](fake_ros.image(np.full((72, 128, 3), 120, np.uint8)))
    assert srv.cameras[-1][:2] == b'\xff\xd8'                           # a JPEG
    node.timers[0]()
    assert len(srv.cameras) == 1                                        # still fresh: left alone
    now[0] = 1.0 + 10.0
    node.timers[0]()
    assert srv.cameras[-1] is None
    node.timers[0]()
    assert len(srv.cameras) == 2                                        # told once, not every tick


def test_the_thumbnail_is_drawn_only_when_show_camera_is_on(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    calls = []
    render = node.map.render
    node.map.render = lambda now, **kw: calls.append(kw) or render(now, **kw)
    node.timers[0]()
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770, show_camera=True)
    render = node.map.render
    node.map.render = lambda now, **kw: calls.append(kw) or render(now, **kw)
    node.timers[0]()
    assert calls == [{'thumbnail': False}, {'thumbnail': True}]


def test_a_search_is_stored_by_the_http_thread_and_applied_by_the_next_tick(
        monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    srv, = server.made
    clock(node)
    node.subs['/eye/objects'](objects_msg({'label': 'bottle', 'x': 1.0, 'y': 0.5}))
    srv.on_select('bottle')                                             # as the HTTP thread does
    assert node.map.state(0.0)['selected'] == ''
    node.timers[0]()
    assert node.map.state(0.0)['selected'] == 'bottle'
    assert srv.maps[-1][1]['objects'][0]['selected'] is True
    srv.on_select('')
    node.timers[0]()
    assert node.map.state(0.0)['selected'] == ''
    assert set(node.pubs) == {'/eye/reset'}                             # searching never moves it
    assert not node.pubs['/eye/reset'].sent


def test_drive_is_off_by_default_no_callback_and_nothing_published(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    assert server.made[0].on_drive is None and set(node.pubs) == {'/eye/reset'}
    assert not node.pubs['/eye/reset'].sent
    clock(node)
    node.timers[0]()
    assert server.made[0].maps[-1][1]['drive'] is False


def test_drive_publishes_each_press_once_and_an_empty_one_means_stop(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770, drive=True)
    srv, = server.made
    clock(node)
    assert srv.on_drive is not None and srv.maps == []
    sent = node.pubs['/eye/goal_object']
    srv.on_drive('bottle')                                              # the HTTP thread
    assert not sent.sent                                                # only tick publishes
    node.timers[0]()
    node.timers[0]()
    assert [m.data for m in sent.sent] == ['bottle']
    srv.on_drive('')
    node.timers[0]()
    assert [m.data for m in sent.sent] == ['bottle', '']
    assert srv.maps[-1][1]['drive'] is True
    assert node.map.state(0.0)['selected'] == ''                        # driving does not highlight


def test_the_goal_status_goes_into_the_state_until_it_is_stale(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    srv, = server.made
    now = clock(node, 1.0)
    node.timers[0]()
    assert srv.maps[-1][1]['goal_status'] is None
    status = {'target': 'bottle', 'state': 'searching', 'message': 'Looking for a bottle'}
    node.subs['/eye/goal_status'](String(json.dumps(status)))
    node.subs['/eye/goal_status'](String('{broken'))                    # ignored
    node.subs['/eye/goal_status'](String('[1, 2]'))                     # not a dict: ignored
    now[0] = 3.5
    node.timers[0]()
    assert srv.maps[-1][1]['goal_status'] == status
    now[0] = 4.5                                                        # 3.5 s old
    node.timers[0]()
    assert srv.maps[-1][1]['goal_status'] is None


def test_a_port_that_is_taken_costs_the_page_not_the_node(monkeypatch, tmp_path, server):
    server.fail = True
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    errors = [text for level, text in node.logger.lines if level == 'error']
    assert len(errors) == 1 and '8770' in errors[0]
    assert node.server is None and '/image_raw' not in node.subs
    node.timers[0]()
    assert (tmp_path / 'field_map' / 'map.png').exists()
    node.close()                                                        # nothing to stop


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def fetch(port, path, body=None):
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}{path}', method='POST' if body is not None else 'GET',
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=5) as reply:
        return reply.read()


def test_the_real_server_serves_the_state_and_takes_a_search(monkeypatch, tmp_path):
    port = free_port()
    _, node = make_node(monkeypatch, tmp_path, port=port, drive=True)
    try:
        assert node.server is not None
        with pytest.raises(urllib.error.HTTPError) as err:
            fetch(port, '/state.json')
        assert err.value.code == 503                                    # before the first tick
        clock(node, 2.0)
        node.subs['/eye/objects'](objects_msg({'label': 'bottle', 'x': 1.0, 'y': 0.5,
                                               'confidence': 0.9}))
        node.timers[0]()
        state = json.loads(fetch(port, '/state.json'))
        assert state['time'] == 2.0 and [o['label'] for o in state['objects']] == ['bottle']
        assert fetch(port, '/map.png')[:4] == b'\x89PNG'
        with pytest.raises(urllib.error.HTTPError) as err:
            fetch(port, '/camera.jpg')
        assert err.value.code == 404
        assert json.loads(fetch(port, '/select', {'label': 'bottle'})) == {'ok': True}
        node.timers[0]()
        state = json.loads(fetch(port, '/state.json'))
        assert state['selected'] == 'bottle' and state['drive'] is True
        assert not node.pubs['/eye/goal_object'].sent
        assert json.loads(fetch(port, '/drive', {'label': 'Bottle'})) == {'ok': True}
        node.timers[0]()
        assert [m.data for m in node.pubs['/eye/goal_object'].sent] == ['bottle']
    finally:
        node.close()


def test_reset_button_publishes_reset_and_the_reset_clears_the_map_and_the_clock(monkeypatch, tmp_path,
                                                                                 server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770)
    node.subs['/odom'](fake_ros.stamped(fake_ros.odometry(0.0, 0.0, 0.0), 1.0))
    node.subs['/state'](fake_ros.stamped(fake_ros.odometry(1.0, 0.75, 0.0), 1.0))
    node.subs['/plan'](fake_ros.path([(1.1, 0.75), (1.8, 1.2)]))
    node.subs['/eye/robot_fix'](fix(1.0, 0.75, 0.0))
    node.subs['/eye/objects'](objects_msg({'label': 'bottle', 'x': 1.5, 'y': 1.0}))
    node.map.select('bottle')
    assert node.map.pose is not None and node.map.ekf_trail and node.map.objects
    node.t0 -= 100.0                                       # the run has gone on for a while

    server.made[0].on_reset()                              # the button, on the HTTP thread
    assert '/eye/reset' not in node.pubs or not node.pubs['/eye/reset'].sent
    node.timers[0]()                                       # tick publishes it ...
    assert len(node.pubs['/eye/reset'].sent) == 1
    node.timers[0]()
    assert len(node.pubs['/eye/reset'].sent) == 1          # ... once per press

    node.subs['/eye/reset'](node.pubs['/eye/reset'].last)  # ROS hands it back to the node
    fm = node.map
    assert fm.pose is None and not fm.ekf_trail and not fm.odom_trail and not fm.fixes
    assert fm.plan is None and not fm.objects and fm.memory is None
    assert not fm.lidar.logodds.any()
    assert fm.query == 'bottle'                            # the search stays
    assert node.now() < 1.0                                # the clock starts again


def test_selected_instance_uses_only_stable_detections_and_stop(monkeypatch, tmp_path, server):
    _, node = make_node(monkeypatch, tmp_path, server=server, port=8770, drive=True)
    now = clock(node)
    node.on_state(fake_ros.odometry(0., 0., 0.))
    server.made[0].on_navigate('bottle', [1., 0.])
    node.apply_requests()
    assert node.drive_pub.last.data == '' and not node.point_pub.sent
    node.on_goal_status(String(json.dumps({'state': 'idle', 'target': ''})))
    near = dict(label='bottle', x=1., y=0., confidence=.6, radius=.05)
    far = dict(near, x=1.8, confidence=.99)
    for i in range(3):
        now[0] += .4
        node.on_objects(objects_msg(far, near))
    assert len(node.point_pub.sent) == 1
    assert node.point_pub.last.header.frame_id == 'world'
    assert node.point_pub.last.pose.position.x == pytest.approx(.825)
    assert node.state(node.now())['goal_status']['target'] == 'bottle'
    node.on_drive('')
    node.apply_requests()
    assert node.point_pub.last.header.frame_id == 'cancel'
    assert node.selected_goal is None


def test_home_tracks_first_state_after_reset_and_waits_for_idle(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path, drive=True)
    node.on_state(fake_ros.odometry(.25, .5, 0.))
    node.on_state(fake_ros.odometry(.9, .5, 0.))
    node.on_navigate('home', None)
    node.apply_requests()
    assert not node.point_pub.sent
    node.on_goal_status(String(json.dumps({'state': 'idle', 'target': ''})))
    assert node.point_pub.last.pose.position.x == .25
    node.on_state(fake_ros.odometry(.26, .5, 0.))
    assert node.state(node.now())['goal_status']['state'] == 'arrived'
    node.on_reset_msg(None)
    assert node.home is None and node.point_pub.last.header.frame_id == 'cancel'
    node.on_state(fake_ros.odometry(.9, .4, 0.))
    assert node.home == (.9, .4)


def test_missing_selection_expires_and_cannot_start_later(monkeypatch, tmp_path):
    _, node = make_node(monkeypatch, tmp_path, drive=True)
    now = clock(node)
    node.on_navigate('cup', [1., .5])
    node.apply_requests()
    node.on_goal_status(String(json.dumps({'state': 'idle', 'target': ''})))
    for i in range(10):
        now[0] += 1.
        node.on_state(fake_ros.odometry(.25, .5, 0.))
        node.on_objects(objects_msg(dict(label='cup', x=1.5, y=.5, confidence=.9)))
    assert not node.point_pub.sent and node.selected_goal.state == 'failed'


def test_the_battery_goes_on_the_page_and_goes_stale(monkeypatch, tmp_path):
    mod, node = make_node(monkeypatch, tmp_path)
    assert node.state(node.now())['battery'] is None
    msg = fake_ros.BatteryState()
    msg.voltage = 11.17
    node.on_battery(msg)
    assert node.state(node.now())['battery']['volts'] == 11.17
    assert node.state(node.now() + 31.0)['battery'] is None             # nothing new for 30 s
    msg.voltage = float('nan')
    node.on_battery(msg)                                                # a bad reading is ignored
    assert node.state(node.now())['battery']['volts'] == 11.17
