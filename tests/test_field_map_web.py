"""The field map's web server: what it serves, and that a page from another site cannot drive it."""
import http.client
import json
import urllib.error
import urllib.request

import pytest

from eye_bringup.field_map_web import MapServer

PNG = b'\x89PNG\r\n\x1a\nfake'
JPEG = b'\xff\xd8\xff\xe0fake'


@pytest.fixture
def served():
    """A running server plus the labels it was asked to select and drive to."""
    picked, driven = [], []
    server = MapServer(port=0, on_select=picked.append, on_drive=driven.append,
                       on_reset=lambda: picked.append('<reset>'))
    server.start()
    yield server, picked, driven
    server.stop()


def call(server, path, body=None, headers=None, raw=None):
    """(status, headers, body) for GET, or POST when a JSON body or raw bytes are given."""
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    request = urllib.request.Request('http://127.0.0.1:%d%s' % (server.port, path), data=data,
                                     headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_page_is_served_with_the_search_box(served):
    status, headers, body = call(served[0], '/')
    assert status == 200
    assert headers['Content-Type'].startswith('text/html')
    assert b'id="q"' in body and b'Find an object' in body


def test_map_and_state_are_unavailable_before_the_first_map(served):
    assert call(served[0], '/map.png')[0] == 503
    assert call(served[0], '/state.json')[0] == 503


def test_map_and_state_are_served_after_set_map(served):
    server = served[0]
    state = {'time': 12.5, 'objects': [{'label': 'bottle', 'x': 1.2, 'y': 0.4}]}
    server.set_map(PNG, state)
    status, headers, body = call(server, '/map.png')
    assert (status, body, headers['Content-Type']) == (200, PNG, 'image/png')
    status, headers, body = call(server, '/state.json?t=1')
    assert status == 200 and headers['Content-Type'] == 'application/json'
    assert json.loads(body) == state


def test_camera_is_404_until_set_and_again_once_cleared(served):
    server = served[0]
    assert call(server, '/camera.jpg')[0] == 404
    server.set_camera(JPEG)
    status, headers, body = call(server, '/camera.jpg')
    assert (status, body, headers['Content-Type']) == (200, JPEG, 'image/jpeg')
    server.set_camera(None)
    assert call(server, '/camera.jpg')[0] == 404


def test_every_response_is_uncacheable(served):
    server = served[0]
    server.set_map(PNG, {})
    for path in ('/', '/map.png', '/state.json', '/camera.jpg', '/nope'):
        assert call(server, path)[1]['Cache-Control'] == 'no-store'


def test_unknown_paths_are_404(served):
    for path in ('/nope', '/..%2f..%2fetc/passwd', '/field_map_web.py', '/select'):
        assert call(served[0], path)[0] == 404
    assert call(served[0], '/nope', body={'label': 'x'})[0] == 404


def test_nan_and_inf_in_the_state_become_null(served):
    server = served[0]
    server.set_map(PNG, {'robot': {'yaw': float('nan')}, 'xs': [float('inf'), 1.0, -float('inf')]})
    text = call(server, '/state.json')[2].decode()
    assert 'NaN' not in text and 'Infinity' not in text
    assert json.loads(text) == {'robot': {'yaw': None}, 'xs': [None, 1.0, None]}


def test_select_calls_back_with_the_stripped_label(served):
    server, picked, driven = served
    status, _, body = call(server, '/select', {'label': '  Bottle \n'})
    assert status == 200 and json.loads(body) == {'ok': True}
    call(server, '/select', {'label': ''})
    assert picked == ['Bottle', ''] and driven == []


def test_select_truncates_long_labels(served):
    call(served[0], '/select', {'label': 'a' * 200})
    assert served[1] == ['a' * 64]


@pytest.mark.parametrize('raw', [b'not json', b'', b'[1, 2]', b'{"label": 3}', b'{"name": "x"}'])
def test_select_refuses_a_body_that_is_not_a_label(served, raw):
    assert call(served[0], '/select', raw=raw)[0] == 400
    assert served[1] == []


def test_select_refuses_another_origin(served):
    server, picked, _ = served
    other = {'Origin': 'http://evil.example'}
    assert call(server, '/select', {'label': 'x'}, other)[0] == 403
    assert call(server, '/select', {'label': 'x'}, {'Origin': 'null'})[0] == 403
    same = {'Origin': 'http://127.0.0.1:%d' % server.port}
    assert call(server, '/select', {'label': 'x'}, same)[0] == 200
    assert picked == ['x']


def test_drive_calls_back_with_a_lower_cased_stripped_label(served):
    server, picked, driven = served
    assert call(server, '/drive', {'label': '  Water Bottle '})[0] == 200
    call(server, '/drive', {'label': ''})
    call(server, '/drive', {'label': 'B' * 200})
    assert driven == ['water bottle', '', 'b' * 64] and picked == []


def test_drive_is_404_without_a_callback():
    server = MapServer(port=0, on_select=lambda label: None)
    server.start()
    try:
        assert call(server, '/drive', {'label': 'bottle'})[0] == 404
    finally:
        server.stop()


def test_drive_refuses_another_origin_and_bad_bodies(served):
    server, _, driven = served
    assert call(server, '/drive', {'label': 'bottle'}, {'Origin': 'http://evil.example'})[0] == 403
    assert call(server, '/drive', raw=b'garbage')[0] == 400
    assert driven == []


def test_requests_naming_another_host_are_refused(served):
    """DNS rebinding: the page and its Origin both say evil.example, so only the Host check catches it."""
    server, picked, driven = served
    server.set_map(PNG, {})
    host = 'evil.example:%d' % server.port
    rebound = {'Host': host, 'Origin': 'http://' + host}
    assert call(server, '/state.json', headers=rebound)[0] == 403
    assert call(server, '/camera.jpg', headers=rebound)[0] == 403
    assert call(server, '/select', {'label': 'x'}, rebound)[0] == 403
    assert call(server, '/drive', {'label': 'x'}, rebound)[0] == 403
    assert picked == [] and driven == []


@pytest.mark.parametrize('host', ['localhost', 'LocalHost', '127.0.0.1', '[::1]', '192.168.1.5'])
def test_requests_naming_localhost_or_an_ip_are_served(served, host):
    server, picked, driven = served
    server.set_map(PNG, {'time': 1})
    named = {'Host': '%s:%d' % (host, server.port)}
    assert call(server, '/state.json', headers=named)[0] == 200
    assert call(server, '/state.json', headers={'Host': host})[0] == 200
    same = dict(named, Origin='http://' + named['Host'])
    assert call(server, '/select', {'label': 'x'}, same)[0] == 200
    assert call(server, '/drive', {'label': 'x'}, same)[0] == 200
    assert picked == ['x'] and driven == ['x']


@pytest.mark.parametrize('host', ['', 'evil.example', 'localhost.evil.example', '127.0.0.1.evil.example',
                                  'evil.example:80', 'localhost:abc', 'user@127.0.0.1', '::1', '[::1',
                                  '[localhost]', '127.0.0.1:80:80', 'a b'])
def test_odd_host_headers_are_refused(served, host):
    assert call(served[0], '/state.json', headers={'Host': host})[0] == 403


def test_a_request_without_a_host_header_is_refused(served):
    server, picked, _ = served
    for method, body in (('GET', None), ('POST', b'{"label": "x"}')):
        conn = http.client.HTTPConnection('127.0.0.1', server.port, timeout=5)
        try:
            conn.putrequest(method, '/select' if body else '/state.json', skip_host=True)
            conn.putheader('Content-Length', str(len(body or b'')))
            conn.endheaders(body)
            assert conn.getresponse().status == 403
        finally:
            conn.close()
    assert picked == []


def test_stop_frees_the_port():
    first = MapServer(port=0)
    first.start()
    port = first.port
    first.stop()
    second = MapServer(port=port)
    second.start()
    try:
        assert second.port == port
    finally:
        second.stop()


def test_starting_on_a_taken_port_raises():
    first = MapServer(port=0)
    first.start()
    try:
        with pytest.raises(OSError):
            MapServer(port=first.port).start()
    finally:
        first.stop()


def test_reset_calls_back_once_per_post_and_needs_no_body(served):
    server, picked, _ = served
    assert call(server, '/reset', raw=b'')[0] == 200
    assert call(server, '/reset', raw=b'{"anything": 1}')[0] == 200
    assert picked == ['<reset>', '<reset>']
    assert call(server, '/reset')[0] == 404                # GET is not a reset


def test_reset_refuses_another_site_and_is_absent_without_a_callback(served):
    server, picked, _ = served
    assert call(server, '/reset', raw=b'', headers={'Origin': 'http://evil.example'})[0] == 403
    assert picked == []
    bare = MapServer(port=0)
    bare.start()
    try:
        assert call(bare, '/reset', raw=b'')[0] == 404
    finally:
        bare.stop()


def test_navigate_allows_home_and_instance_but_no_arbitrary_waypoint(served):
    server, _, _ = served
    sent = []
    assert call(server, '/navigate', {'label': 'home'})[0] == 404
    server.on_navigate = lambda name, xy: sent.append((name, xy))
    assert call(server, '/navigate', {'label': 'home'})[0] == 200
    assert call(server, '/navigate', {'label': 'cup', 'near': [1., 2.]})[0] == 200
    for xy in (None, [1], [1, True], [float('nan'), 1], 'bad'):
        assert call(server, '/navigate', {'label': 'cup', 'near': xy})[0] == 400
    assert call(server, '/navigate', {'label': 'home'}, {'Origin': 'http://other.example'})[0] == 403
    assert sent == [('home', None), ('cup', [1., 2.])]
