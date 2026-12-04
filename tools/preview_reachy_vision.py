"""Serve a read-only Reachy camera and OWLv2 detections on localhost."""
import argparse
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from inspect_open_target import Owlv2Predictor, colour_match, open_target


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

    def set_query(self, phrase):
        with self.lock:
            if phrase != self.phrase:
                self.phrase = phrase
                self.revision += 1
                self.overlay = None
                self.matches = 0

    def add_camera_frame(self, image, jpeg):
        now = time.monotonic()
        with self.lock:
            self.captures += 1
            self.capture = (self.captures, image, now)
            self.raw = jpeg
            self.last_camera = now
            self.camera = 'Live'

    def status(self):
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_camera
            return {
                'query': self.phrase, 'camera': self.camera if elapsed < 3 or self.camera != 'Live'
                else 'Camera interrupted', 'model': self.model,
                'frame': self.captures, 'prediction': self.predictions if self.overlay else 0,
                'camera_age': round(elapsed, 1) if self.last_camera else None,
                'detection_age': round(now - self.last_overlay, 1) if self.overlay else None,
                'matches': self.matches,
            }


def encode(image):
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Could not encode the preview frame.')
    return jpeg.tobytes()


def camera_loop(camera_port, preview):
    while True:
        try:
            with socket.create_connection(('127.0.0.1', camera_port), timeout=12) as camera:
                with camera.makefile('rb') as frames:
                    if frames.readline(32).strip() != b'REACHY_PREVIEW/1':
                        raise RuntimeError('Reachy did not start the camera stream.')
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
        except (OSError, RuntimeError, cv2.error) as exc:
            print(f'Camera disconnected: {exc}', flush=True)
        with preview.lock:
            preview.camera = 'Camera disconnected · reconnecting'
        time.sleep(2)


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
        if capture is None or previous == (capture[0], revision) or time.monotonic() - capture[2] > 3:
            time.sleep(0.08)
            continue
        frame_id, frame, captured_at = capture
        previous = (frame_id, revision)
        try:
            boxes = sorted(model(frame, phrase), key=lambda item: -item.score)
            matches = [item for item in boxes if item.score >= 0.20 and
                       colour_match(frame, phrase, item) is not False]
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
            if not self.allowed() or self.path != '/query':
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                self.send_error(400)
                return
            if self.headers.get_content_type() != 'application/json' or not 0 < size <= 512:
                self.send_error(400)
                return
            try:
                value = json.loads(self.rfile.read(size))['query']
                phrase = open_target('find the ' + value)
            except (KeyError, TypeError, ValueError):
                phrase = None
            if not phrase:
                self.send_error(400)
                return
            preview.set_query(phrase)
            self.respond(200, b'{}', 'application/json')

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--camera-port', type=int, default=18107, help='Local SSH tunnel port')
    parser.add_argument('--query', default='blue shoe')
    args = parser.parse_args()
    phrase = open_target('find the ' + args.query)
    if not phrase:
        parser.error('--query needs one object description')
    model = Owlv2Predictor(args.model_dir)
    preview = Preview(phrase)
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(preview)) as server:
        threading.Thread(target=camera_loop, args=(args.camera_port, preview), daemon=True).start()
        threading.Thread(target=detect_loop, args=(preview, model), daemon=True).start()
        print(f'Preview at http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
