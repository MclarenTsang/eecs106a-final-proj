"""tools/calibrate_camera.py on rendered checkerboards with a known camera (B1)."""
import math
import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

import calibrate_camera  # noqa: E402
from make_checkerboard import board  # noqa: E402
from eye_perception.camera_info import camera_yaml_text, load_camera_yaml, write_camera_yaml  # noqa: E402
from eye_perception.synthetic import Scene, camera_matrix  # noqa: E402
from eye_perception.tag_localizer import make_T  # noqa: E402

K_TRUE = camera_matrix(828.0)
SQUARE = 0.025
SQUARES = (9, 7)                       # -> 8 x 6 inner corners
SRC = board(*SQUARES, 60)              # half-square margin, so 10 x 8 squares overall


def rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = (f(a) for a in (ax, ay, az) for f in (math.cos, math.sin))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def board_views():
    """15 views: centred, toward every edge and corner, tilted up to ~40 deg."""
    face = np.diag([1.0, -1.0, -1.0])                    # board facing the camera
    views = []
    for (u, v), d in zip([(0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0),
                          (0, 0), (-0.5, 0.5), (0.5, -0.5), (0.7, 0.6), (-0.7, -0.6), (0, 0)],
                         [0.6, 0.75, 0.75, 0.75, 0.75, 0.7, 0.7, 0.7, 0.7, 0.9, 0.65, 0.65, 0.8, 0.8, 0.5]):
        i = len(views)
        tilt = rot(math.radians(35 * math.sin(1.7 * i)), math.radians(40 * math.cos(1.3 * i)),
                   math.radians(20 * math.sin(i)))
        views.append(make_T(face @ tilt, [0.26 * u * d, 0.15 * v * d, d]))
    return views


def render_views():
    half_w = (SQUARES[0] + 1) * SQUARE / 2.0
    half_h = (SQUARES[1] + 1) * SQUARE / 2.0
    images = []
    for T in board_views():
        scene = Scene(K_TRUE, background=150)
        scene.add_plane(SRC, half_w, half_h, T)
        images.append(scene.render())
    return images


@pytest.fixture(scope='module')
def images():
    return render_views()


def test_board_points_are_row_by_row():
    p = calibrate_camera.board_points(3, 2, 0.1)
    assert p.shape == (6, 3)
    assert np.allclose(p[:4, :2], [[0, 0], [0.1, 0], [0.2, 0], [0, 0.1]])


def test_recovers_the_camera(images):
    r = calibrate_camera.calibrate(images, 8, 6, SQUARE)
    assert len(r['used']) == len(images)
    assert r['rms'] < 0.5                                       # B1 bar is 1.0 px on real images
    K = r['K']
    assert K[0, 0] == pytest.approx(828.0, rel=0.005)
    assert K[1, 1] == pytest.approx(828.0, rel=0.005)
    assert K[0, 2] == pytest.approx(K_TRUE[0, 2], abs=4.0)
    assert K[1, 2] == pytest.approx(K_TRUE[1, 2], abs=4.0)
    assert np.all(np.abs(r['dist']) < 0.05)                     # the renderer has no distortion
    assert r['image_size'] == (1280, 720)


def test_too_few_boards_is_an_error(images):
    blank = np.full((720, 1280, 3), 150, np.uint8)
    with pytest.raises(ValueError, match='at least 5'):
        calibrate_camera.calibrate(images[:3] + [blank] * 4, 8, 6, SQUARE)


def test_mixed_resolutions_are_an_error(images):
    small = cv2.resize(images[1], (640, 360))
    with pytest.raises(ValueError, match='one resolution'):
        calibrate_camera.calibrate([images[0], small] + images[2:], 8, 6, SQUARE)


def test_command_line_writes_camera_yaml(images, tmp_path, capsys):
    folder = tmp_path / 'board'
    folder.mkdir()
    for i, image in enumerate(images):
        cv2.imwrite(str(folder / f'{i:02d}.png'), image)
    cv2.imwrite(str(folder / 'zz_no_board.png'), np.full((720, 1280, 3), 150, np.uint8))
    (folder / 'zz_broken.jpg').write_bytes(b'not a picture')
    out = tmp_path / 'camera.yaml'
    calibrate_camera.main([str(folder), '--cols', '8', '--rows', '6', '--square', str(SQUARE),
                           '--out', str(out), '--debug-dir', str(tmp_path / 'dbg')])
    printed = capsys.readouterr().out
    assert 'RMS reprojection error' in printed and 'meets' in printed
    assert 'zz_no_board.png: no board found' in printed
    assert 'zz_broken.jpg: could not read it' in printed
    assert len(os.listdir(tmp_path / 'dbg')) == len(images)

    cam = load_camera_yaml(out)
    assert (cam['width'], cam['height']) == (1280, 720)
    assert cam['K'][0, 0] == pytest.approx(828.0, rel=0.005)
    text = out.read_text()
    assert text.startswith('# Calibrated ') and '1280x720' in text and 'RMS reprojection error' in text


def test_camera_yaml_round_trip(tmp_path):
    K = np.array([[830.0, 0.0, 641.0], [0.0, 829.0, 358.0], [0.0, 0.0, 1.0]])
    dist = [0.1, -0.2, 0.001, 0.002, 0.05]
    path = tmp_path / 'c.yaml'
    write_camera_yaml(path, K, dist, 1280, 720, comments=['hello'])
    cam = load_camera_yaml(path)
    assert np.allclose(cam['K'], K) and np.allclose(cam['dist'], dist)
    assert cam['distortion_model'] == 'plumb_bob'
    text = camera_yaml_text(K, dist, 1280, 720)
    assert 'projection_matrix' in text and 'rectification_matrix' in text


def test_checked_in_camera_yaml_loads():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'src', 'eye_perception', 'config', 'camera.yaml')
    cam = load_camera_yaml(path)
    assert cam['K'].shape == (3, 3) and cam['K'][2, 2] == 1.0
    assert cam['width'] > 0 and cam['height'] > 0


def test_make_checkerboard_layout():
    img = board(9, 7, 10)
    assert img.shape == (7 * 10 + 10, 9 * 10 + 10)               # half-square margin each side
    assert img[5, 5] == 0 and img[5, 15] == 255                  # first square black, next white
    assert img[0, 0] == 255                                      # margin is white
