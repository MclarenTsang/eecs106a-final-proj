"""Serve the operator's search console on localhost: Reachy's camera, OWLv2 detections, and
the controls to find an object and send it to the base station.

It connects through a plain SSH tunnel to the operator port of `bridge.py --mode follow` on the
robot (reachy_bridge/README.md). The page starts and stops a search, switches the head between
scanning on its own and manual aim, and when the same object is isolated on two still frames
sends it to the bridge, which hands it to the TurtleBot's base station. Against the old
`preview_stream.py` (camera only) the page shows the camera and detections and nothing else.
Everything listens on 127.0.0.1 only; the detector runs on this computer.
"""
import argparse
import json
import queue
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'reachy_bridge'))

from reachy_bridge import protocol
from inspect_open_target import Owlv2Predictor, colour_match, open_target
from eye_mission.open_vision import isolate
import vision_search

CAMERA_ONLY = 'Camera only. Start bridge.py --mode follow on the robot to search.'
COMMANDS = ('/query', '/search/start', '/search/stop', '/search/style', '/search/nudge')


class Preview:
    def __init__(self, phrase):
        self.lock = threading.Lock()
        self.phrase = phrase
        self.camera = 'Connecting to Reachy'
        self.model = 'Loading OWLv2'
        self.capture = None
        self.raw = self.overlay = None
        self.last_camera = self.last_overlay = 0.0
        self.captures = self.predictions = self.matches = 0
        self.revision = 0
        self.search = vision_search.Search()
        self.link = None        # None, 'operator' (the bridge) or 'camera' (the old read-only stream)
        self.sock = None
        self.header = None      # the newest frame header from the bridge
        self.outbox = queue.Queue()

    def _set_phrase(self, phrase):
        if phrase != self.phrase:
            self.phrase = phrase
            self.revision += 1
            self.overlay = None
            self.matches = 0

    def set_query(self, phrase):
        with self.lock:
            self._post(self.search.set_phrase(phrase))
            self._set_phrase(phrase)

    def _post(self, messages):
        """Queue messages for the writer thread. Call with the lock held so they stay in order."""
        for message in messages:
            self.outbox.put(message)

    def _stamp(self):
        return self.header.get('stamp') if self.header else None

    def tick(self):
        with self.lock:
            self._post(self.search.tick(time.monotonic()))

    def connected(self, link, sock=None):
        with self.lock:
            while not self.outbox.empty():
                self.outbox.get_nowait()
            self.link, self.sock = link, sock

    def disconnected(self):
        with self.lock:
            self.link = self.sock = self.header = None
            self.camera = 'Camera disconnected · reconnecting'
            self.search.abort('Lost the connection to Reachy. It is following again.')

    def start_search(self, phrase):
        with self.lock:
            if self.link != 'operator':
                return False
            self._set_phrase(phrase)
            self._post(self.search.start(phrase, self._stamp()))
            return True

    def stop_search(self):
        with self.lock:
            if self.link != 'operator':
                return False
            self._post(self.search.stop())
            return True

    def set_style(self, style):
        with self.lock:
            if self.link != 'operator':
                return False
            self._post(self.search.set_style(style, self._stamp()))
            return True

    def nudge(self, direction):
        with self.lock:
            if self.link != 'operator' or self.search.style != 'manual':
                return False
            self._post([vision_search.nudge(direction)])
            return True

    def add_camera_frame(self, image, jpeg, header=None):
        now = time.monotonic()
        with self.lock:
            self.captures += 1
            self.capture = (self.captures, image, now, header)
            self.raw = jpeg
            self.last_camera = now
            self.camera = 'Live'
            if header is not None:
                self.header = header

    def status(self):
        self.tick()
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_camera
            header = self.header or {}
            message = {'camera': CAMERA_ONLY, None: 'Not connected to Reachy.'}.get(
                self.link, self.search.message)
            return {
                'query': self.phrase, 'camera': self.camera if elapsed < 3 or self.camera != 'Live'
                else 'Camera interrupted', 'model': self.model,
                'frame': self.captures, 'prediction': self.predictions if self.overlay else 0,
                'camera_age': round(elapsed, 1) if self.last_camera else None,
                'detection_age': round(now - self.last_overlay, 1) if self.overlay else None,
                'matches': self.matches,
                'search': self.search.state, 'search_message': message, 'style': self.search.style,
                'bridge_mode': header.get('mode'), 'base_station': header.get('ros'),
                'camera_only': self.link == 'camera', 'operator': self.link == 'operator',
            }


def encode(image):
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Could not encode the preview frame.')
    return jpeg.tobytes()


def read_camera_only(sock, preview):
    """The old preview_stream.py: an ASCII greeting, then length-prefixed JPEGs and nothing else."""
    with sock.makefile('rb') as frames:
        if frames.readline(32).strip() != b'REACHY_PREVIEW/1':
            raise RuntimeError('Reachy did not start the camera stream.')
        preview.connected('camera')
        while header := frames.read(4):
            if len(header) != 4:
                break
            size, = struct.unpack('!I', header)
            if not 4 <= size <= 2_000_000:
                raise RuntimeError('Unexpected Reachy camera frame size.')
            jpeg = frames.read(size)
            if len(jpeg) != size:
                break
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                preview.add_camera_frame(frame, jpeg)


def read_operator(sock, preview):
    """The bridge's operator stream: protocol messages, each frame's header kept with its JPEG."""
    preview.connected('operator', sock)
    while True:
        header, jpeg = protocol.receive(sock)
        if header.get('type') != 'frame' or not 4 <= len(jpeg) <= 2_000_000:
            continue
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            preview.add_camera_frame(frame, jpeg, header)


def read_stream(sock, preview):
    """Read whichever stream answered until it ends. The new framing starts with a zero byte (the
    top byte of a header length); the old stream starts with the ASCII 'R' of its greeting."""
    first = sock.recv(1, socket.MSG_PEEK)
    if first == b'\x00':
        read_operator(sock, preview)
    elif first == b'R':
        read_camera_only(sock, preview)
    elif first:
        raise RuntimeError('Reachy did not start a known camera stream.')


def camera_loop(camera_port, preview):
    while True:
        try:
            with socket.create_connection(('127.0.0.1', camera_port), timeout=12) as sock:
                read_stream(sock, preview)
        except (OSError, RuntimeError, ValueError, KeyError, cv2.error) as exc:
            print(f'Camera disconnected: {exc}', flush=True)
        preview.disconnected()
        time.sleep(2)


def deliver(preview):
    """Send the next queued operator message, or drop it if the bridge is not connected."""
    message = preview.outbox.get()
    sock = preview.sock
    if sock is None:
        return
    try:
        sock.sendall(protocol.pack(message))
    except OSError as exc:
        print(f'Could not send {message["type"]} to Reachy: {exc}', flush=True)
        sock.close()    # a half-written message would corrupt the stream, so reconnect


def writer_loop(preview):
    while True:
        deliver(preview)


def detect_loop(preview, model):
    try:
        model.load()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        with preview.lock:
            preview.model = 'Model could not load'
        print(f'Could not load OWLv2: {exc}', flush=True)
        return

    previous = None
    while True:
        with preview.lock:
            capture, phrase, revision = preview.capture, preview.phrase, preview.revision
            preview.model = 'Detector ready'
        preview.tick()
        if capture is None or previous == (capture[0], revision) or time.monotonic() - capture[2] > 3:
            time.sleep(0.08)
            continue
        frame_id, frame, captured_at, header = capture
        previous = (frame_id, revision)
        try:
            boxes = sorted(model(frame, phrase), key=lambda item: -item.score)
            matches = [item for item in boxes if item.score >= 0.20 and
                       colour_match(frame, phrase, item) is not False]
            status, isolated = isolate(boxes, frame, phrase)
            shown = frame.copy()
            for item in matches[:8]:
                x1, y1, x2, y2 = map(round, item.box)
                cv2.rectangle(shown, (x1, y1), (x2, y2), (72, 255, 171), 2)
                cv2.putText(shown, f'{phrase} {item.score:.0%}', (max(3, x1), max(19, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (72, 255, 171), 2, cv2.LINE_AA)
            overlay = encode(shown)
        except (cv2.error, ImportError, RuntimeError, ValueError) as exc:
            with preview.lock:
                preview.model = 'Inference interrupted'
            print(f'Inference failed: {exc}', flush=True)
            time.sleep(1)
            continue
        with preview.lock:
            if revision == preview.revision:
                preview.overlay = overlay
                preview.last_overlay = captured_at
                preview.predictions += 1
                preview.matches = len(matches)
                if header is not None:
                    preview._post(preview.search.result(
                        header, status, isolated, (frame.shape[1], frame.shape[0]), phrase,
                        time.monotonic()))


def run_command(preview, path, body):
    """Carry out one page command. Returns the HTTP status: 400 for a bad request, 409 when the
    bridge is not connected (or only the camera-only stream is) or the head is not in manual."""
    try:
        if path in ('/query', '/search/start'):
            phrase = open_target('find the ' + body['query'])
            if not phrase:
                return 400
            if path == '/query':
                preview.set_query(phrase)
                return 200
            return 200 if preview.start_search(phrase) else 409
        if path == '/search/style':
            style = body['style']
            if style not in vision_search.STYLES:
                return 400
            return 200 if preview.set_style(style) else 409
        if path == '/search/nudge':
            direction = body['direction']
            if direction not in vision_search.NUDGES:
                return 400
            return 200 if preview.nudge(direction) else 409
        if not isinstance(body, dict):
            return 400
        return 200 if preview.stop_search() else 409
    except (KeyError, TypeError, ValueError):
        return 400


def handler_for(preview):
    html = Path(__file__).with_name('reachy_vision_preview.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, data, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            expected = f'127.0.0.1:{self.server.server_port}'
            return self.headers.get('Host') == expected and self.headers.get('Origin', 'http://' + expected) == 'http://' + expected

        def do_GET(self):
            if not self.allowed():
                self.send_error(403)
                return
            route = self.path.split('?', 1)[0]
            if route == '/':
                self.respond(200, html, 'text/html; charset=utf-8')
            elif route == '/status':
                self.respond(200, json.dumps(preview.status()).encode(), 'application/json')
            elif route in ('/camera.jpg', '/detections.jpg'):
                with preview.lock:
                    frame = preview.raw if route == '/camera.jpg' else preview.overlay
                self.respond(200, frame, 'image/jpeg') if frame else self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                size = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                size = -1
            # Read a small body first: closing with it unread can reset the connection and lose
            # the error response.
            body = self.rfile.read(size) if 0 < size <= 512 else b''
            if not self.allowed() or self.path not in COMMANDS:
                self.send_error(403)
                return
            if self.headers.get_content_type() != 'application/json' or not 0 < size <= 512:
                self.send_error(400)
                return
            try:
                value = json.loads(body)
            except ValueError:
                value = None
            status = run_command(preview, self.path, value)
            if status == 200:
                self.respond(200, b'{}', 'application/json')
            else:
                self.send_error(status)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--camera-port', type=int, default=18107,
                        help="Local SSH tunnel port to the bridge's operator port (or the old preview stream)")
    parser.add_argument('--query', default='blue shoe')
    args = parser.parse_args()
    phrase = open_target('find the ' + args.query)
    if not phrase:
        parser.error('--query needs one object description')
    model = Owlv2Predictor(args.model_dir)
    preview = Preview(phrase)
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(preview)) as server:
        threading.Thread(target=camera_loop, args=(args.camera_port, preview), daemon=True).start()
        threading.Thread(target=writer_loop, args=(preview,), daemon=True).start()
        threading.Thread(target=detect_loop, args=(preview, model), daemon=True).start()
        print(f'Preview at http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
