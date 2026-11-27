"""tools/perception_check.py and view_camera.py's saving and tag readout, on rendered frames.

The frames are saved as JPEGs named frame_<stamp>.jpg, exactly as view_camera.py
--record writes them, then checked the way B1's tape test and B2's checkpoint test
will be on hardware.
"""
import math
import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

import perception_check  # noqa: E402
import view_camera  # noqa: E402
from eye_perception.synthetic import Scene, camera_matrix, look_at  # noqa: E402
from eye_perception.tag_localizer import inv_T, make_T, rot_z  # noqa: E402
from eye_perception.tag_pipeline import load_tags  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, 'src', 'eye_perception', 'config')
TAGS = os.path.join(CONFIG, 'tags.yaml')
CAMERA = os.path.join(CONFIG, 'camera.yaml')       # placeholder f = 828: matches the renderer
K = camera_matrix()
T_WORLD_CAM = look_at([0.8, -1.0, 0.75], [0.5, 0.4, 0.0])
ROBOT = np.array([0.6, 0.6, math.radians(80)])


def render(anchor=True, robot=True):
    cfg, robot_tags, anchor_tags, _ = load_tags(TAGS)
    scene = Scene(K)
    if anchor:
        scene.add_tag_world(10, cfg['anchor_tag_size'], T_WORLD_CAM, anchor_tags[10])
    if robot:
        T_world_robot = make_T(rot_z(ROBOT[2]), [ROBOT[0], ROBOT[1], 0.0])
        scene.add_tag_world(2, cfg['robot_tag_size'], T_WORLD_CAM, T_world_robot @ robot_tags[2])
    return scene.render()


def record(folder, frames, t0=1764000000.0, dt=0.25):
    """Save frames as view_camera.py --record does."""
    for n, image in enumerate(frames):
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        view_camera.save_jpeg(str(folder), t0 + n * dt, jpeg.tobytes())


def test_frame_names_carry_the_stamp(tmp_path):
    assert view_camera.frame_name(1764000000.25) == 'frame_1764000000.250.jpg'
    p = view_camera.save_jpeg(str(tmp_path / 'x'), 12.5, b'\xff\xd8jpeg')
    assert os.path.basename(p) == 'frame_12.500.jpg' and open(p, 'rb').read() == b'\xff\xd8jpeg'
    assert perception_check.stamp_of(p, 7, 4.0) == 12.5
    assert perception_check.stamp_of('/x/IMG_0042.jpg', 8, 4.0) == 2.0      # no stamp: index / fps


def test_b1_tape_check_and_b2_checkpoint_check(tmp_path, capsys):
    record(tmp_path / 'run', [render()] * 4)
    tape = float(np.linalg.norm((inv_T(T_WORLD_CAM) @ load_tags(TAGS)[2][10])[:3, 3]))
    rows, stats = perception_check.main([
        str(tmp_path / 'run'), '--camera', CAMERA, '--tags', TAGS,
        '--tag', '10', '--expect-range', f'{tape:.4f}',
        '--expect-pose', *map(str, ROBOT),
        '--annotate', str(tmp_path / 'ann'), '--csv', str(tmp_path / 'run.csv')])
    out = capsys.readouterr().out
    assert len(rows) == 4 and all(r['fix'] for r in rows)
    assert abs(stats['range_error_pct']) < 2.0 and 'PASS, B1' in out
    assert stats['fix_err_median'] < 0.05 and 'PASS, B2' in out
    assert len(os.listdir(tmp_path / 'ann')) == 4
    lines = open(tmp_path / 'run.csv').read().splitlines()
    assert lines[0].startswith('frame,stamp,ids') and len(lines) == 5


def test_stale_camera_is_reported(tmp_path, capsys):
    # Anchor only in the first frame; the robot alone 2 s later is past camera_pose_max_age.
    record(tmp_path / 'run', [render(robot=False), render(anchor=False)], dt=2.0)
    rows, _ = perception_check.main([str(tmp_path / 'run'), '--camera', CAMERA, '--tags', TAGS])
    assert rows[0]['camera'] is not None and rows[1]['fix'] is None and rows[1]['stale']
    assert 'camera pose stale' in capsys.readouterr().out


def test_wrong_resolution_is_refused(tmp_path):
    record(tmp_path / 'run', [cv2.resize(render(), (640, 360))])
    with pytest.raises(SystemExit, match='camera.yaml is for 1280x720'):
        perception_check.main([str(tmp_path / 'run'), '--camera', CAMERA, '--tags', TAGS])


def test_view_camera_check_draws_tags_and_warns_on_size():
    checker = view_camera.TagChecker(CAMERA, TAGS)
    frame = render()
    shown = checker(frame)
    assert shown.shape == frame.shape and not np.array_equal(shown, frame)
    small = checker(cv2.resize(frame, (640, 360)))
    assert small.shape == (360, 640, 3)


def test_view_camera_records_from_a_fake_bridge(tmp_path, monkeypatch):
    """The real receive loop: a bridge on localhost sends 3 frames and hangs up."""
    import socket
    import threading

    import protocol

    ok, jpeg = cv2.imencode('.jpg', render(), [cv2.IMWRITE_JPEG_QUALITY, 90])
    server = socket.create_server(('127.0.0.1', 0))
    port = server.getsockname()[1]

    def bridge():
        conn, _ = server.accept()
        with conn:
            for n in range(3):
                conn.sendall(protocol.pack({'type': 'frame', 'stamp': 100.0 + 0.25 * n,
                                            'head_yaw': 0.0, 'seq': n}, jpeg.tobytes()))
            # Hang up politely: stop sending, then read (and ignore) the viewer's sync pings
            # until it closes. Closing with unread data would reset the connection and drop
            # frames still in flight, which a real bridge (it reads its pings) never does.
            conn.shutdown(socket.SHUT_WR)
            conn.settimeout(5)
            while conn.recv(4096):
                pass
        server.close()

    threading.Thread(target=bridge, daemon=True).start()
    shown = []
    monkeypatch.setattr(protocol, 'PORT', port)
    monkeypatch.setattr(view_camera.cv2, 'imshow', lambda name, img: shown.append(img))
    monkeypatch.setattr(view_camera.cv2, 'waitKey', lambda ms: -1)
    monkeypatch.setattr(view_camera.cv2, 'destroyAllWindows', lambda: None)
    view_camera.main(['127.0.0.1', '--record', str(tmp_path / 'rec'), '--check',
                      '--camera', CAMERA, '--tags', TAGS])
    names = sorted(os.listdir(tmp_path / 'rec'))
    assert names == ['frame_100.000.jpg', 'frame_100.250.jpg', 'frame_100.500.jpg']
    assert open(tmp_path / 'rec' / names[0], 'rb').read() == jpeg.tobytes()   # bytes unchanged
    assert len(shown) == 3 and not np.array_equal(shown[0], render())        # tags drawn


def test_overlay_ranges_match_the_tape():
    from eye_perception.overlay import tag_ranges
    from eye_perception.tag_detector import detect

    cfg, _, anchor_tags, _ = load_tags(TAGS)
    found = detect(render(robot=False))
    ranges = tag_ranges(found, {10: cfg['anchor_tag_size']}, K)
    tape = np.linalg.norm((inv_T(T_WORLD_CAM) @ anchor_tags[10])[:3, 3])
    assert ranges[10][0] == pytest.approx(tape, rel=0.01)
