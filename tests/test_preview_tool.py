"""The operator console tool against a fake bridge. No torch, no model, no robot."""
import http.client
import json
import socket
import struct
import threading
import time
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

import preview_reachy_vision as tool
from eye_mission.open_vision import Detection
from reachy_bridge import protocol

JPEG = cv2.imencode('.jpg', np.full((360, 640, 3), (200, 60, 30), np.uint8))[1].tobytes()


def frame_header(seq, stamp=None, **fields):
    header = {'type': 'frame', 'seq': seq, 'stamp': 1000.0 + seq if stamp is None else stamp,
              'head_yaw': 0.2, 'head_pitch': 0.1, 'mode': 'manual', 'moving': False,
              'width': 1920, 'height': 1080, 'ros': True}
    return dict(header, **fields)


def wait_for(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.01)


def check_contract_message(message):
    """The operator-to-bridge messages in reachy_bridge/README.md and nothing else."""
    kind = message['type']
    number = (int, float)
    if kind == 'mode':
        assert message['mode'] in ('follow', 'scan', 'manual')
    elif kind == 'look':
        assert isinstance(message['pan'], number) and isinstance(message['pitch'], number)
    elif kind == 'nudge':
        assert isinstance(message['pan'], number) and isinstance(message['pitch'], number)
    elif kind == 'target':
        assert isinstance(message['phrase'], str) and message['phrase']
        assert len(message['box']) == 4 and all(isinstance(v, number) for v in message['box'])
        x1, y1, x2, y2 = message['box']
        assert x2 > x1 and y2 > y1
        assert isinstance(message['score'], number) and isinstance(message['stamp'], number)
    else:
        raise AssertionError(f'not a contract message: {message}')
    assert set(message) <= {'type', 'mode', 'pan', 'pitch', 'phrase', 'box', 'score', 'stamp', 'bytes'}


@pytest.fixture
def pair():
    client, bridge = socket.socketpair()
    client.settimeout(5)
    bridge.settimeout(5)
    yield client, bridge
    client.close()
    bridge.close()


def operator_preview():
    preview = tool.Preview('blue shoe')
    preview.connected('operator')
    return preview


def sent(preview):
    messages = []
    while not preview.outbox.empty():
        messages.append(preview.outbox.get_nowait())
    return messages


# the stream client

def test_operator_stream_is_parsed_with_each_frames_header_kept(pair):
    client, bridge = pair
    for seq in (1, 2, 3):
        bridge.sendall(protocol.pack(frame_header(seq, mode='scan', ros=False), JPEG))
    bridge.sendall(protocol.pack({'type': 'something_new'}))
    bridge.close()
    preview = tool.Preview('blue shoe')
    with pytest.raises(ConnectionError):
        tool.read_stream(client, preview)
    assert preview.captures == 3
    _, image, _, header = preview.capture
    assert image.shape == (360, 640, 3)
    assert header['seq'] == 3 and header['mode'] == 'scan' and header['width'] == 1920
    assert preview.raw == JPEG
    status = preview.status()
    assert status['operator'] and not status['camera_only']
    assert status['bridge_mode'] == 'scan' and status['base_station'] is False
    assert status['style'] == 'auto' and status['search'] == 'idle'


def test_old_stream_is_detected_and_the_page_stays_camera_only(pair):
    client, bridge = pair
    bridge.sendall(b'REACHY_PREVIEW/1\n')
    for _ in range(2):
        bridge.sendall(struct.pack('!I', len(JPEG)) + JPEG)
    bridge.close()
    preview = tool.Preview('blue shoe')
    tool.read_stream(client, preview)
    assert preview.captures == 2 and preview.capture[3] is None
    status = preview.status()
    assert status['camera_only'] and not status['operator']
    assert status['bridge_mode'] is None and status['base_station'] is None
    assert 'bridge.py --mode follow' in status['search_message']
    assert not preview.start_search('blue shoe')
    assert tool.run_command(preview, '/search/start', {'query': 'blue shoe'}) == 409
    assert tool.run_command(preview, '/search/stop', {}) == 409
    assert tool.run_command(preview, '/search/style', {'style': 'manual'}) == 409
    assert tool.run_command(preview, '/search/nudge', {'direction': 'left'}) == 409
    assert tool.run_command(preview, '/query', {'query': 'red cup'}) == 200
    assert preview.phrase == 'red cup'
    assert preview.outbox.empty()


def test_unknown_stream_is_refused(pair):
    client, bridge = pair
    bridge.sendall(b'HTTP/1.1 400 Bad Request\r\n')
    with pytest.raises(RuntimeError):
        tool.read_stream(client, tool.Preview('blue shoe'))


def test_losing_the_bridge_ends_the_search_and_forgets_the_bridge_state():
    preview = operator_preview()
    preview.add_camera_frame(np.zeros((4, 4, 3), np.uint8), JPEG, frame_header(1))
    assert preview.start_search('blue shoe')
    preview.disconnected()
    status = preview.status()
    assert status['search'] == 'idle' and status['bridge_mode'] is None
    assert status['search_message'] == 'Not connected to Reachy.'
    assert not status['operator'] and not preview.nudge('left')


def test_messages_are_written_to_the_bridge_in_order_and_are_valid(pair):
    client, bridge = pair
    preview = tool.Preview('blue shoe')
    preview.connected('operator', client)
    assert preview.set_style('manual') and preview.start_search('blue shoe')
    assert preview.nudge('left') and preview.nudge('up')
    assert preview.stop_search()
    received = []
    for _ in range(4):
        tool.deliver(preview)
    for _ in range(4):
        header, payload = protocol.receive(bridge)
        assert payload == b'' and header.pop('bytes') == 0
        check_contract_message(header)
        received.append(header)
    assert [m['type'] for m in received] == ['mode', 'nudge', 'nudge', 'mode']
    assert received[0] == {'type': 'mode', 'mode': 'manual'}
    assert received[1]['pan'] == pytest.approx(0.0873, abs=1e-3) and received[1]['pitch'] == 0
    assert received[2]['pitch'] == pytest.approx(-0.0873, abs=1e-3) and received[2]['pan'] == 0
    assert received[3] == {'type': 'mode', 'mode': 'follow'}
    assert preview.outbox.empty()


def test_deliver_drops_messages_when_not_connected_and_reconnect_forgets_them():
    preview = operator_preview()
    assert preview.set_style('manual') and preview.nudge('left') and preview.nudge('left')
    preview.sock = None
    tool.deliver(preview)           # no socket: dropped, does not raise
    assert preview.outbox.qsize() == 1
    preview.connected('operator')
    assert preview.outbox.qsize() == 0


def test_a_failed_write_closes_the_socket_so_the_reader_reconnects(pair):
    client, bridge = pair
    preview = tool.Preview('blue shoe')
    preview.connected('operator', client)
    preview.set_style('manual')
    preview.nudge('left')
    client.close()
    tool.deliver(preview)
    assert client.fileno() == -1


def test_nudge_is_only_available_in_manual_style():
    preview = operator_preview()
    assert not preview.nudge('left') and preview.outbox.empty()
    assert preview.set_style('manual') and preview.nudge('left')
    assert [m['type'] for m in sent(preview)] == ['nudge']
    assert preview.set_style('auto')
    assert not preview.nudge('left')


def test_new_phrase_from_the_query_box_stops_a_running_search():
    preview = operator_preview()
    preview.start_search('blue shoe')
    assert sent(preview) == [{'type': 'mode', 'mode': 'scan'}]
    preview.set_query('blue shoe')
    assert sent(preview) == []
    preview.set_query('red cup')
    assert sent(preview) == [{'type': 'mode', 'mode': 'follow'}]
    assert preview.search.state == 'idle'


def test_stuck_hold_resumes_scanning_when_the_page_polls_status(monkeypatch):
    preview = operator_preview()
    preview.start_search('blue shoe')
    preview.search.result(frame_header(1, stamp=1.0), 'isolated', Detection((1., 1., 5., 5.), .5),
                          (640, 360), 'blue shoe', 0.0)
    assert preview.search.state == 'holding'
    sent(preview)
    monkeypatch.setattr(tool.time, 'monotonic', lambda: tool.vision_search.HOLD_TIMEOUT + 1)
    assert preview.status()['search'] == 'scanning'
    assert sent(preview) == [{'type': 'mode', 'mode': 'scan'}]


# the whole path: bridge frames in, detector, search rules, target out

class FakeModel:
    def __init__(self):
        self.calls = 0

    def load(self):
        pass

    def __call__(self, frame, phrase):
        self.calls += 1
        return [Detection((100., 50., 200., 150.), 0.5)]


def run_fake_bridge(bridge, stop, received, **fields):
    def send_frames():
        seq = 0
        while not stop.is_set():
            seq += 1
            try:
                bridge.sendall(protocol.pack(frame_header(seq, **fields), JPEG))
            except OSError:
                return
            time.sleep(0.05)

    def read_messages():
        while not stop.is_set():
            try:
                header, _ = protocol.receive(bridge)
            except (OSError, ValueError):
                return
            received.append(header)

    for work in (send_frames, read_messages):
        threading.Thread(target=work, daemon=True).start()


def read_until_closed(sock, preview):
    try:
        tool.read_stream(sock, preview)
    except OSError:
        pass


def test_manual_search_locks_on_two_still_frames_and_sends_the_scaled_target(pair):
    client, bridge = pair
    preview = tool.Preview('blue shoe')
    stop, received = threading.Event(), []
    run_fake_bridge(bridge, stop, received)
    threading.Thread(target=read_until_closed, args=(client, preview), daemon=True).start()
    threading.Thread(target=tool.writer_loop, args=(preview,), daemon=True).start()
    threading.Thread(target=tool.detect_loop, args=(preview, FakeModel()), daemon=True).start()
    try:
        wait_for(lambda: preview.status()['operator'] and preview.captures > 0)
        assert tool.run_command(preview, '/search/style', {'style': 'manual'}) == 200
        assert tool.run_command(preview, '/search/start', {'query': 'blue shoe'}) == 200
        wait_for(lambda: any(m['type'] == 'target' for m in received))
        assert tool.run_command(preview, '/search/nudge', {'direction': 'right'}) == 200
        wait_for(lambda: any(m['type'] == 'nudge' for m in received))
    finally:
        stop.set()
    for message in received:
        message.pop('bytes')
        check_contract_message(message)
    types = [m['type'] for m in received]
    assert types[:2] == ['mode', 'target'] and received[0]['mode'] == 'manual'
    target = received[types.index('target')]
    assert target['phrase'] == 'blue shoe' and target['score'] == 0.5
    assert target['box'] == [300.0, 150.0, 600.0, 450.0]       # 1920 x 1080 over a 640 x 360 JPEG
    assert preview.search.state == 'idle' and 'Sent blue shoe' in preview.search.message
    assert types.count('target') == 1


# the HTTP endpoints

@pytest.fixture
def server():
    preview = tool.Preview('blue shoe')
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), tool.handler_for(preview))
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    yield preview, httpd
    httpd.shutdown()
    httpd.server_close()


def call(httpd, method, path, body=None, headers=None, raw=None):
    port = httpd.server_port
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    sent_headers = {'Host': f'127.0.0.1:{port}', 'Content-Type': 'application/json'}
    sent_headers.update(headers or {})
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    sent_headers = {k: v for k, v in sent_headers.items() if v is not None}
    connection.request(method, path, data, sent_headers)
    response = connection.getresponse()
    payload = response.read()
    connection.close()
    return response.status, payload


def test_status_reports_the_search_the_style_and_the_bridge(server):
    preview, httpd = server
    preview.connected('operator')
    preview.add_camera_frame(np.zeros((4, 4, 3), np.uint8), JPEG, frame_header(1, mode='follow'))
    code, payload = call(httpd, 'GET', '/status')
    state = json.loads(payload)
    assert code == 200
    assert state['search'] == 'idle' and state['style'] == 'auto'
    assert state['bridge_mode'] == 'follow' and state['base_station'] is True
    assert state['operator'] is True and state['camera_only'] is False
    assert state['search_message']


def test_page_is_served_and_has_the_controls(server):
    _, httpd = server
    code, page = call(httpd, 'GET', '/')
    assert code == 200
    for needle in (b'id="find"', b'id="back"', b'name="style"', b'data-dir="up"', b'data-dir="right"'):
        assert needle in page


def test_search_endpoints_drive_the_search_and_queue_valid_messages(server):
    preview, httpd = server
    preview.connected('operator')
    assert call(httpd, 'POST', '/search/start', {'query': 'blue shoe'}) == (200, b'{}')
    assert call(httpd, 'POST', '/search/style', {'style': 'manual'})[0] == 200
    assert call(httpd, 'POST', '/search/nudge', {'direction': 'down'})[0] == 200
    assert call(httpd, 'POST', '/search/stop', {})[0] == 200
    messages = sent(preview)
    assert [m['type'] for m in messages] == ['mode', 'mode', 'nudge', 'mode']
    assert [m.get('mode') for m in messages if m['type'] == 'mode'] == ['scan', 'manual', 'follow']
    for message in messages:
        check_contract_message(message)
    assert messages[2]['pitch'] > 0                             # down is positive pitch


def test_start_search_sets_the_detector_phrase(server):
    preview, httpd = server
    preview.connected('operator')
    revision = preview.revision
    assert call(httpd, 'POST', '/search/start', {'query': 'red cup'})[0] == 200
    assert preview.phrase == 'red cup' and preview.revision == revision + 1


@pytest.mark.parametrize(('path', 'body'), [
    ('/search/start', {}), ('/search/start', {'query': ''}), ('/search/start', {'query': 5}),
    ('/search/start', {'query': 'blue shoe and red cup'}), ('/search/start', ['blue shoe']),
    ('/search/start', 'blue shoe'),
    ('/search/style', {}), ('/search/style', {'style': 'turbo'}), ('/search/style', {'style': ['auto']}),
    ('/search/nudge', {}), ('/search/nudge', {'direction': 'sideways'}),
    ('/search/nudge', {'direction': ['left']}), ('/search/nudge', {'direction': 5}),
    ('/search/stop', [1]), ('/query', {'query': ''}), ('/query', {}),
])
def test_bad_bodies_are_rejected_before_anything_is_sent(server, path, body):
    preview, httpd = server
    preview.connected('operator')
    preview.search.set_style('manual')
    assert call(httpd, 'POST', path, body)[0] == 400
    assert preview.outbox.empty() and preview.search.state == 'idle'


def test_malformed_json_wrong_type_and_size_limits_are_rejected(server):
    preview, httpd = server
    preview.connected('operator')
    assert call(httpd, 'POST', '/search/start', raw=b'{not json')[0] == 400
    assert call(httpd, 'POST', '/search/start', {'query': 'blue shoe'},
                headers={'Content-Type': 'text/plain'})[0] == 400
    assert call(httpd, 'POST', '/search/start', raw=b'')[0] == 400
    for path, body in (('/search/start', {'query': 'x' * 600}), ('/search/stop', {'pad': 'x' * 600})):
        try:
            assert call(httpd, 'POST', path, body)[0] == 400
        except ConnectionError:
            pass            # the server may close on an oversize body before the client has read the 400
    assert preview.outbox.empty()


def test_nothing_is_available_without_the_operator_stream_or_outside_manual(server):
    preview, httpd = server
    for path, body in (('/search/start', {'query': 'blue shoe'}), ('/search/stop', {}),
                       ('/search/style', {'style': 'manual'}), ('/search/nudge', {'direction': 'left'})):
        assert call(httpd, 'POST', path, body)[0] == 409
    preview.connected('operator')
    assert call(httpd, 'POST', '/search/nudge', {'direction': 'left'})[0] == 409     # style is auto
    assert preview.outbox.empty()


def test_host_origin_and_path_checks_apply_to_every_endpoint(server):
    preview, httpd = server
    preview.connected('operator')
    for path in tool.COMMANDS:
        body = {'query': 'blue shoe', 'style': 'manual', 'direction': 'left'}
        assert call(httpd, 'POST', path, body, headers={'Host': 'evil.example'})[0] == 403
        assert call(httpd, 'POST', path, body, headers={'Origin': 'http://evil.example'})[0] == 403
    assert call(httpd, 'POST', '/search/other', {})[0] == 403
    assert call(httpd, 'GET', '/status', headers={'Host': 'evil.example'})[0] == 403
    assert preview.outbox.empty()


def test_server_listens_on_loopback_only(server):
    _, httpd = server
    assert httpd.server_address[0] == '127.0.0.1'
