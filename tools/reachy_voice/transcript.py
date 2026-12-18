"""What was heard and said, for the field map page's transcript strip.

    log = Transcript()
    serve(log, port=8772)              # GET /transcript.json, POST /clear (laptop only)
    log.add('you', 'Eve, list all')
    log.add('reachy', 'Most sure first: a bottle, 80 percent.')
    log.starting(5)                    # the page shows "Eve starts talking in 5 s"
    log.listening()

The page can also send a typed command (POST /command {"text": ...}) and turn the microphones
off and on (POST /mic {"on": false}). serve() takes the functions that do those.

The page asks for /transcript.json?since=<last id> about once a second. If this isn't running,
the page shows no transcript and no toggle.
"""
import collections
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

KEEP = 200               # lines kept for the full history


class Transcript:

    def __init__(self, keep=KEEP, clock=time.time):
        self.lock = threading.Lock()
        self.lines = collections.deque(maxlen=keep)
        self.next_id = 1
        self.command = ''
        self.processing = self.speaking = False
        self.levels = collections.deque(maxlen=14)
        self.clock = clock
        self.status = 'off'             # 'starting', 'listening', 'reconnecting' or 'off'
        self.starts_at = None           # clock time Eve starts talking, while 'starting'
        self.mic_on = True              # False while the page has muted the microphones
        self.volume = None              # Eve's speaker volume 0-100, None if unknown

    def add(self, who, text):
        if not text:
            return
        with self.lock:
            self.lines.append({'id': self.next_id, 't': self.clock(), 'who': who, 'text': text})
            self.next_id += 1

    def clear(self):
        with self.lock:
            self.lines.clear()
            self.command = ''

    def thinking(self, active, command=None):
        with self.lock:
            self.processing = active
            if command:
                self.command = command

    def microphone(self, samples, speaking):
        """Share only chunk levels, never audio, with the waveform."""
        with self.lock:
            self.speaking = speaking
            if len(samples):
                peak = float(max(abs(samples.min()), abs(samples.max())))
                self.levels.append(0 if speaking else min(1., round(peak * 6, 3)))

    def starting(self, seconds):
        with self.lock:
            self.status, self.starts_at = 'starting', self.clock() + seconds

    def reconnecting(self):
        with self.lock:
            self.status, self.starts_at = 'reconnecting', None

    def listening(self):
        with self.lock:
            self.status, self.starts_at = 'listening', None

    def snapshot(self, since=0):
        with self.lock:
            starts_in = None
            if self.status == 'starting':
                starts_in = max(0.0, self.starts_at - self.clock())
            return {'status': 'thinking' if self.processing else self.status, 'starts_in': starts_in,
                    'mic': self.mic_on, 'volume': self.volume,
                    'command': self.command, 'speaking': self.speaking, 'levels': list(self.levels),
                    'lines': [line for line in self.lines if line['id'] > since]}


def serve(log, port, host='127.0.0.1', on_command=None, on_volume=None):
    """Serve `log` on a thread. Any page may read it (the field map is on another port).
    on_command(text) runs a typed command (it should speak the reply); None turns /command off.
    on_volume(level) sets Reachy's volume and returns the level set; None turns /volume off."""

    class Handler(BaseHTTPRequestHandler):

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path != '/transcript.json':
                return self._send(404, {'error': 'not found'})
            try:
                since = int(parse_qs(url.query).get('since', ['0'])[0])
            except ValueError:
                since = 0
            self._send(200, log.snapshot(since))

        def do_OPTIONS(self):              # the browser asks first before a JSON POST
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.end_headers()

        def _body(self):
            try:
                n = min(int(self.headers.get('Content-Length') or 0), 4096)
                return json.loads(self.rfile.read(n) or b'{}')
            except (ValueError, json.JSONDecodeError):
                return {}

        def do_POST(self):
            # Only pages on this computer (the field map) may change anything: a command can
            # drive the robot, and any other web page open in the browser could send one.
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).hostname not in ('127.0.0.1', 'localhost'):
                return self._send(403, {'error': 'only pages on this computer'})
            is_json = self.headers.get('Content-Type', '').split(';')[0].strip() == 'application/json'
            path = urlparse(self.path).path
            if path in ('/mic', '/command', '/volume') and not is_json:
                return self._send(415, {'error': 'send JSON'})
            if path == '/clear':
                log.clear()
                return self._send(200, {'ok': True})
            if path == '/mic':
                log.mic_on = bool(self._body().get('on', True))
                return self._send(200, {'mic': log.mic_on})
            if path == '/volume' and on_volume is not None:
                try:
                    level = int(self._body().get('volume'))
                except (TypeError, ValueError):
                    return self._send(400, {'error': 'volume 0-100'})
                try:
                    log.volume = on_volume(max(0, min(100, level)))
                except Exception as err:          # Reachy's daemon not reachable
                    return self._send(502, {'error': str(err)})
                return self._send(200, {'volume': log.volume})
            if path == '/command' and on_command is not None:
                text = str(self._body().get('text', '')).strip()[:200]
                if not text:
                    return self._send(400, {'error': 'no text'})
                return self._send(200, {'reply': on_command(text)})
            self._send(404, {'error': 'not found'})

        def log_message(self, *args):      # quiet: the page asks every second
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name='transcript').start()
    return server
