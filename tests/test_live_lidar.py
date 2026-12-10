"""The live LiDAR view (tools/live_lidar) must stay receive-only and show the LiDAR map."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'live_lidar'
sys.path.insert(0, str(TOOL))

from live_view import OFF, live_view  # noqa: E402


def test_the_bridge_allows_no_publishers():
    config = (TOOL / 'listen_only.json5').read_text(encoding='utf-8')
    assert 'publishers:' not in config
    assert '"/scan"' in config


def test_nothing_in_the_tool_names_the_drive_topic():
    files = [path for path in TOOL.iterdir() if path.is_file()]
    assert len(files) >= 5
    for path in files:
        assert 'cmd_vel' not in path.read_text(encoding='utf-8'), path.name


def test_live_view_keeps_the_lidar_displays_and_turns_off_the_rest():
    eye = (ROOT / 'src' / 'eye_bringup' / 'rviz' / 'eye.rviz').read_text(encoding='utf-8')
    config = yaml.safe_load(live_view(eye))['Visualization Manager']
    enabled = {display['Name']: display['Enabled'] for display in config['Displays']}
    assert enabled['LiDAR map'] and enabled['LaserScan']
    assert set(OFF) <= set(enabled) and not any(enabled[name] for name in OFF)
    view = config['Views']['Current']
    assert (view['X'], view['Y'], view['Scale']) == (0, 0, 110)
