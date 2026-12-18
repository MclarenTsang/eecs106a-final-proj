"""A tiny web server for the field map: the page, the latest map picture, Reachy's camera image, the
state behind them, and three write routes: /select (highlight an object by name), /drive (hand the
name to whoever drives the robot; only there when the owner asks for it) and /reset (start a clean
run; only there when the owner asks for it). Stdlib only, so the same
code runs in the ROS node and in the no-ROS demo. Every request must name localhost or an IP address
in its Host header, which keeps a page that rebinds its own DNS name to this machine from reading or
driving it."""
import ipaddress
import json
import math
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'field_map_ui.html')
LABEL_MAX = 64
BODY_MAX = 4096


def _finite(value):
    """JSON has no NaN or inf; the page reads null as "unknown"."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _host_is_local(host):
    """True for a Host header that is localhost or an IP literal (not a DNS name), with or without a port."""
    if not host:
        return False
    if host.startswith('['):
        name, bracket, rest = host[1:].partition(']')
        if not bracket or (rest and not (rest[0] == ':' and rest[1:].isdigit())):
            return False
    else:
        name, colon, port = host.partition(':')
        if colon and not port.isdigit():
            return False
        if name.lower() == 'localhost':
            return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server bind a port that is in use; elsewhere it only
    # skips TIME_WAIT, which a quick restart needs.
    allow_reuse_address = os.name != 'nt'

    def handle_error(self, request, client_address):
        # Browsers abandon image requests all the time; that is not worth a traceback.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):

    def log_message(self, *args):
        pass

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _text(self, code, text):
        self._send(code, text.encode(), 'text/plain; charset=utf-8')

    def _refuse(self, code, text):
        """Answer a POST early. The unread body is dropped first: closing a socket that still holds
        unread data resets the connection on Windows, and the client then never sees the answer."""
        try:
            self.rfile.read(min(int(self.headers.get('Content-Length') or 0), BODY_MAX))
        except (ValueError, OSError):
            pass
        self._text(code, text)

    def do_GET(self):
        if not _host_is_local(self.headers.get('Host')):
            return self._text(403, 'unexpected Host header')
        owner = self.server.owner
        path = urlsplit(self.path).path
        if path in ('/', '/index.html'):
            try:
                with open(PAGE, 'rb') as f:
                    return self._send(200, f.read(), 'text/html; charset=utf-8')
            except OSError:
                return self._text(500, 'field_map_ui.html is missing')
        if path not in ('/map.png', '/state.json', '/camera.jpg'):
            return self._text(404, 'not found')
        with owner.lock:
            png, state, jpeg = owner.png, owner.state, owner.jpeg
        if path == '/camera.jpg':
            if jpeg is None:
                return self._text(404, 'no camera image')
            return self._send(200, jpeg, 'image/jpeg')
        if png is None:
            return self._text(503, 'no map yet')
        if path == '/map.png':
            return self._send(200, png, 'image/png')
        self._send(200, state, 'application/json')

    def do_POST(self):
        if not _host_is_local(self.headers.get('Host')):
            return self._refuse(403, 'unexpected Host header')
        owner = self.server.owner
        path = urlsplit(self.path).path
        callback = {'/select': owner.on_select, '/drive': owner.on_drive,
                    '/reset': owner.on_reset, '/navigate': owner.on_navigate}.get(path)
        if path != '/select' and callback is None:
            return self._refuse(404, 'not found')
        origin = self.headers.get('Origin')
        if origin is not None and urlsplit(origin).netloc != self.headers.get('Host'):
            return self._refuse(403, 'cross-origin request refused')
        if path == '/reset':              # no body: the request itself is the message
            try:
                self.rfile.read(min(int(self.headers.get('Content-Length') or 0), BODY_MAX))
            except (ValueError, OSError):
                pass
            callback()
            return self._send(200, b'{"ok": true}', 'application/json')
        try:
            length = int(self.headers.get('Content-Length', ''))
            if not 0 <= length <= BODY_MAX:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            if path == '/navigate':
                label = data['label']
                near = data.get('near')
                if not isinstance(label, str) or not 0 < len(label.strip()) <= LABEL_MAX:
                    raise ValueError
                if near is None:
                    if label != 'home':
                        raise ValueError
                elif (not isinstance(near, list) or len(near) != 2 or
                      not all(type(x) in (float, int) and math.isfinite(x) for x in near)):
                    raise ValueError
                callback(label.strip().lower(), near)
                return self._send(200, b'{"ok": true}', 'application/json')
            label = data['label']
            if not isinstance(label, str):
                raise ValueError
        except (ValueError, KeyError, TypeError, OverflowError):
            return self._text(400, 'expected JSON {"label": "..."}')
        label = label.strip()[:LABEL_MAX]
        if callback is not None:
            # Driving matches class names exactly, so the label is normalised here, not by the caller.
            callback(label.lower() if path == '/drive' else label)
        self._send(200, b'{"ok": true}', 'application/json')


class MapServer:

    def __init__(self, host='127.0.0.1', port=8770, on_select=None, on_drive=None, on_reset=None, on_navigate=None):
        self.host = host
        self.port = port
        self.on_select = on_select
        self.on_drive = on_drive
        self.on_navigate = on_navigate if on_drive else None
        self.on_reset = on_reset
        self.lock = threading.Lock()
        self.png = self.state = self.jpeg = None
        self._httpd = None
        self._thread = None

    def start(self):
        self._httpd = _Server((self.host, self.port), _Handler)
        self._httpd.owner = self
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        self._thread.start()

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def set_map(self, png, state):
        body = json.dumps(_finite(state), allow_nan=False).encode()
        with self.lock:
            self.png, self.state = png, body

    def set_camera(self, jpeg):
        with self.lock:
            self.jpeg = jpeg
