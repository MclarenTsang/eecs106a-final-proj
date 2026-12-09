"""eye.rviz and the `rviz` launch argument (D3). Nothing here starts RViz or ROS."""
import os
import re

import pytest

yaml = pytest.importorskip('yaml')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRINGUP = os.path.join(ROOT, 'src', 'eye_bringup')

# display name -> (class, topic). Topics are the ones in docs/interfaces.md.
DISPLAYS = {
    'Obstacle grid': ('rviz_default_plugins/Map', '/eye/obstacle_grid'),
    'Costmap': ('rviz_default_plugins/Map', '/costmap'),
    'LiDAR map': ('rviz_default_plugins/Map', '/lidar_map'),
    'Plan': ('rviz_default_plugins/Path', '/plan'),
    'State (EKF)': ('rviz_default_plugins/Odometry', '/state'),
    'Ground truth (sim)': ('rviz_default_plugins/Odometry', '/sim/ground_truth'),
    'Robot fix': ('rviz_default_plugins/PoseWithCovariance', '/eye/robot_fix'),
    'Camera pose': ('rviz_default_plugins/Pose', '/eye/camera_pose'),
    'LaserScan': ('rviz_default_plugins/LaserScan', '/scan'),
    'TF': ('rviz_default_plugins/TF', None),
}


@pytest.fixture(scope='module')
def config():
    with open(os.path.join(BRINGUP, 'rviz', 'eye.rviz')) as f:
        return yaml.safe_load(f)


def displays(config):
    return {d['Name']: d for d in config['Visualization Manager']['Displays']}


def tools(config):
    return {t['Class'].split('/')[-1]: t for t in config['Visualization Manager']['Tools']}


def test_fixed_frame_is_world(config):
    assert config['Visualization Manager']['Global Options']['Fixed Frame'] == 'world'


def test_no_display_is_missing_or_extra(config):
    assert set(displays(config)) == set(DISPLAYS)


@pytest.mark.parametrize('name', sorted(DISPLAYS))
def test_display_class_and_topic(config, name):
    cls, topic = DISPLAYS[name]
    display = displays(config)[name]
    assert display['Class'] == cls
    assert display['Enabled'] is True
    if topic:
        assert display['Topic']['Value'] == topic


def test_scan_is_best_effort(config):
    assert displays(config)['LaserScan']['Topic']['Reliability Policy'] == 'Best Effort'


def test_goal_tool_publishes_on_goal(config):
    assert tools(config)['SetGoal']['Topic']['Value'] == '/goal'


def test_publish_point_stays_on_clicked_point(config):
    assert tools(config)['PublishPoint']['Topic']['Value'] == '/clicked_point'


def test_view_is_top_down_over_the_arena(config):
    view = config['Visualization Manager']['Views']['Current']
    assert view['Class'] == 'rviz_default_plugins/TopDownOrtho'
    assert (view['X'], view['Y']) == (1.5, 1)    # middle of the 3 m by 2 m arena


@pytest.mark.parametrize('name', ['sim', 'robot'])
def test_launch_file_declares_rviz_off_by_default(name):
    # The `launch` package is not installed outside ROS, so read the source.
    with open(os.path.join(BRINGUP, 'launch', name + '.launch.py')) as f:
        source = f.read()
    assert re.search(r"DeclareLaunchArgument\('rviz',\s*default_value='false'", source)
    assert "IfCondition(LaunchConfiguration('rviz'))" in source
    assert "'rviz', 'eye.rviz'" in source


def test_config_is_installed_with_the_package():
    with open(os.path.join(BRINGUP, 'setup.py')) as f:
        assert "glob('rviz/*.rviz')" in f.read()
    with open(os.path.join(BRINGUP, 'package.xml')) as f:
        assert '<exec_depend>rviz2</exec_depend>' in f.read()
