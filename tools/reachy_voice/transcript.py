"""What was heard and said, for the field map page's transcript strip.

    log = Transcript()
    serve(log, port=8772)              # GET /transcript.json, POST /clear (laptop only)
    log.add('you', 'Eve, list all')
    log.add('reachy', 'Most sure first: a bottle, 80 percent.')
    log.starting(5)                    # the page shows "Eve starts talking in 5 s"
    log.listening()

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
        self.status = 'off'             # 'starting', 'listening' or 'off'
        self.starts_at = None           # clock time Eve starts talking, while 'starting'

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

    def listening(self):
        with self.lock:
            self.status, self.starts_at = 'listening', None

    def snapshot(self, since=0):
        with self.lock:
            starts_in = None
            if self.status == 'starting':
                starts_in = max(0.0, self.starts_at - self.clock())
            return {'status': 'thinking' if self.processing else self.status, 'starts_in': starts_in,
                    'command': self.command, 'speaking': self.speaking, 'levels': list(self.levels),
                    'lines': [line for line in self.lines if line['id'] > since]}


def serve(log, port, host='127.0.0.1'):
    """Serve `log` on a thread. Any page may read it (the field map is on another port)."""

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

        def do_POST(self):
            if urlparse(self.path).path != '/clear':
                return self._send(404, {'error': 'not found'})
            log.clear()
            self._send(200, {'ok': True})

        def log_message(self, *args):      # quiet: the page asks every second
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name='transcript').start()
    return server
