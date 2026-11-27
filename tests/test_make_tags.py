"""tools/make_tags.py: print-ready tag sheets that the detector reads at the size they claim (A4)."""
import os
import struct

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

import make_tags  # noqa: E402
from eye_perception.tag_detector import Detector  # noqa: E402
from eye_perception.tag_pipeline import load_tags  # noqa: E402

CFG = load_tags(make_tags.DEFAULT_TAGS)[0]
# One tag from each group, and the size tags.yaml gives that group, in mm.
CASES = [(0, 'robot', CFG['robot_tag_size']), (10, 'anchor', CFG['anchor_tag_size']),
         (20, 'box', CFG['box_tag_size'])]


def read(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


@pytest.mark.parametrize('tag_id, group, size', CASES)
def test_sheet_is_detected_at_the_requested_size(tmp_path, tag_id, group, size):
    make_tags.main(['--ids', str(tag_id), '--out', str(tmp_path)])
    img = read(tmp_path / f'tag_{tag_id:02d}_{group}.png')
    assert img.shape == (3300, 2550)                         # US Letter at 300 dpi
    found = Detector(CFG['dictionary']).detect(img)
    assert list(found) == [tag_id]
    c = found[tag_id]
    side = np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])
    assert side == pytest.approx(size * 1000 / 25.4 * 300, abs=2)
    assert np.allclose(c.mean(axis=0), [2550 / 2, 3300 / 2], atol=2)       # centred


def test_ruler_is_100_mm(tmp_path):
    make_tags.main(['--ids', '10', '--out', str(tmp_path)])
    img = read(tmp_path / 'tag_10_anchor.png')
    # The ruler is the lowest thing on the page: its end ticks reach the last dark row.
    last = np.flatnonzero((img < 128).any(axis=1))[-1]
    cols = np.flatnonzero((img[last - 5:last + 1] < 128).any(axis=0))
    assert cols[-1] - cols[0] + 1 == pytest.approx(100 / 25.4 * 300, abs=1)


def test_quiet_zone_and_footer_are_clear_of_the_tag(tmp_path):
    make_tags.main(['--ids', '10', '--out', str(tmp_path)])
    img = read(tmp_path / 'tag_10_anchor.png')
    c = Detector(CFG['dictionary']).detect(img)[10]
    cell = (c[1, 0] - c[0, 0]) / 7
    x0, x1, y1 = int(c[:, 0].min()), int(c[:, 0].max()), int(c[:, 1].max())
    assert (img[y1 + 1:y1 + int(cell) - 1, x0:x1 + 1] == 255).all()    # white below the tag
    assert (img[y1 + int(cell) + 2:] < 128).any()                      # text and ruler after it


def test_a4(tmp_path):
    make_tags.main(['--ids', '10', '--paper', 'a4', '--out', str(tmp_path)])
    assert read(tmp_path / 'tag_10_anchor.png').shape == (3508, 2480)


def test_ids_limits_the_output(tmp_path):
    make_tags.main(['--ids', '1', '4', '21', '--out', str(tmp_path)])
    assert sorted(os.listdir(tmp_path)) == ['tag_01_robot.png', 'tag_04_robot.png', 'tag_21_box.png']


def test_all_tags_by_default(tmp_path, capsys):
    make_tags.main(['--out', str(tmp_path)])
    cfg, robot, anchors, boxes = load_tags(make_tags.DEFAULT_TAGS)
    assert len(os.listdir(tmp_path)) == len(robot) + len(anchors) + len(boxes)
    assert str(tmp_path) in capsys.readouterr().out


def test_size_override(tmp_path):
    make_tags.main(['--ids', '10', '--size-mm', '60', '--out', str(tmp_path)])
    c = Detector(CFG['dictionary']).detect(read(tmp_path / 'tag_10_anchor.png'))[10]
    assert np.linalg.norm(c[1] - c[0]) == pytest.approx(60 / 25.4 * 300, abs=2)


def test_oversize_tag_is_written_full_size_and_reported(tmp_path, capsys):
    make_tags.main(['--ids', '10', '--size-mm', '400', '--out', str(tmp_path)])
    out = capsys.readouterr().out
    assert 'larger sheet or a print shop' in out
    img = read(tmp_path / 'tag_10_anchor.png')
    assert img.shape[1] > 2550 and img.shape[0] > 3300         # grown past Letter
    c = Detector(CFG['dictionary']).detect(img)[10]
    assert np.linalg.norm(c[1] - c[0]) == pytest.approx(400 / 25.4 * 300, abs=2)


def test_fitting_tag_has_no_note(tmp_path, capsys):
    make_tags.main(['--ids', '10', '--out', str(tmp_path)])
    assert 'print shop' not in capsys.readouterr().out


def test_unknown_id_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        make_tags.main(['--ids', '99', '--out', str(tmp_path)])


def test_png_records_300_dpi(tmp_path):
    make_tags.main(['--ids', '10', '--out', str(tmp_path)])
    data = (tmp_path / 'tag_10_anchor.png').read_bytes()
    i = data.index(b'pHYs')
    assert struct.unpack('>IIB', data[i + 4:i + 13]) == (11811, 11811, 1)       # pixels per metre
