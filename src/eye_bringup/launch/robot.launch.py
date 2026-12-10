"""Start the navigation stack, optionally with the Reachy TCP client and RViz.

The TurtleBot driver must already publish /odom and /scan and accept /cmd_vel.
See docs/setup.md for the fixed-head startup and hardware checks.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import PythonExpression, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from eye_bringup.calibration import validate_paths


def reachy_client(context):
    host = LaunchConfiguration('reachy_host').perform(context)
    if not host:
        return []
    return [Node(package='eye_bringup', executable='reachy_bridge_node', output='screen',
                 parameters=[{'host': ParameterValue(host, value_type=str),
                              'camera_file': LaunchConfiguration('camera_file')}])]


def validate_calibration(context):
    """Require explicit, existing calibration inputs before starting any nodes."""
    validate_paths(*(LaunchConfiguration(name).perform(context)
                     for name in ('reachy_host', 'tags_file', 'camera_file')))
    return []


def generate_launch_description():
    params = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'params.yaml')
    dds = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'fastdds_shm.xml')
    rviz_config = os.path.join(get_package_share_directory('eye_bringup'), 'rviz', 'eye.rviz')
    laser = {key: ParameterValue(LaunchConfiguration(key), value_type=float)
             for key in ('laser_x', 'laser_y', 'laser_yaw')}

    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='pure_pursuit | feedback_lin'),
        DeclareLaunchArgument('rviz', default_value='false', description='open RViz'),
        DeclareLaunchArgument('goal_object', default_value='',
                              description='YOLO class to drive to (for example bottle); empty '
                                          'waits for one on /eye/goal_object'),
        DeclareLaunchArgument('autonomy', default_value='true',
                              description='start the planner and controller. false for keyboard '
                                          'driving: the controller sends a stop on /cmd_vel every '
                                          'tick even with no goal, which fights teleop'),
        DeclareLaunchArgument('reachy_host', default_value='',
                              description='Reachy TCP bridge host, or empty for external image topics'),
        DeclareLaunchArgument('camera_file', default_value='',
                              description='Measured camera YAML; required with reachy_host'),
        DeclareLaunchArgument('tags_file', default_value='',
                              description='Measured tag layout YAML; required'),
        DeclareLaunchArgument('head_tracker', default_value='false'),
        DeclareLaunchArgument('tag_follow', default_value='false',
                              description='bench test: head follows the robot tag in the image, '
                                          'no anchor needed; overrides head_tracker'),
        DeclareLaunchArgument('reachy_pivot', default_value='',
                              description='Measured world x,y of the Reachy pan axis'),
        DeclareLaunchArgument('camera_pose_max_age', default_value='0.0',
                              description='s to keep the camera pose with no anchor in view; '
                                          '0 keeps the last one until an anchor is seen again'),
        DeclareLaunchArgument('arena_width', default_value='2.0'),
        DeclareLaunchArgument('arena_height', default_value='1.5'),
        DeclareLaunchArgument('laser_x', default_value='0.0', description='Laser forward of axle (m)'),
        DeclareLaunchArgument('laser_y', default_value='0.0', description='Laser left of axle (m)'),
        DeclareLaunchArgument('laser_yaw', default_value='0.0', description='Laser yaw in base (rad)'),
        DeclareLaunchArgument('floor_reference', default_value='',
                              description='Empty-arena colour reference image for tag-free mapping'),
        DeclareLaunchArgument('yolo_model', default_value='',
                              description='YOLO .pt or .onnx weights for untagged obstacle localization'),
        DeclareLaunchArgument('yolo_conf', default_value='0.45',
                              description='Minimum YOLO confidence threshold'),
        DeclareLaunchArgument('yolo_classes', default_value='',
                              description='Optional comma-separated YOLO class names/ids to keep'),
        DeclareLaunchArgument('yolo_ignore_classes', default_value='person',
                              description='Optional comma-separated YOLO classes to ignore'),
        DeclareLaunchArgument('field_map', default_value='false',
                              description='write the field map (LiDAR map + what Reachy sees) to '
                                          '<field_map_dir>/map.png; open index.html there'),
        DeclareLaunchArgument('field_map_dir', default_value='field_map',
                              description='folder for the field map, relative to where you launch'),
        DeclareLaunchArgument('field_map_margin', default_value='1.5',
                              description='field map: m of room shown around the arena (Reachy may '
                                          'stand outside it)'),
        DeclareLaunchArgument('field_map_camera', default_value='false',
                              description='field map: also add the camera thumbnail to map.png '
                                          '(the web page shows the camera either way)'),
        DeclareLaunchArgument('field_map_port', default_value='8770',
                              description='field map: serve a web page on this port; 0 turns it off'),
        DeclareLaunchArgument('field_map_host', default_value='127.0.0.1',
                              description='field map: address the page listens on; use 0.0.0.0 '
                                          'inside a Docker container and publish the port with '
                                          '-p 127.0.0.1:8770:8770'),
        DeclareLaunchArgument('field_map_drive', default_value='false',
                              description='field map page: show the Drive button, which publishes '
                                          'the chosen object on /eye/goal_object and so moves the '
                                          'robot'),
        DeclareLaunchArgument('v_cruise', default_value='0.08'),
        DeclareLaunchArgument('fix_timeout', default_value='4.0',
                              description='s the controller keeps driving with no new camera fix '
                                          '(odometry only). 12 got the figure 8 past a bottle '
                                          'that hid the robot from Reachy'),
        DeclareLaunchArgument('require_lidar_clearance', default_value='false'),
        DeclareLaunchArgument('planner_lidar', default_value='true',
                              description='false: plan around what Reachy sees only (the '
                                          'controller still stops for LiDAR obstacles)'),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                               os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE', dds)),
        OpaqueFunction(function=validate_calibration),
        OpaqueFunction(function=reachy_client),

        Node(package='eye_perception', executable='perception_node', output='screen',
             parameters=[params, {'tags_file': LaunchConfiguration('tags_file'),
                          'arena_width': ParameterValue(LaunchConfiguration('arena_width'),
                                                        value_type=float),
                          'arena_height': ParameterValue(LaunchConfiguration('arena_height'),
                                                         value_type=float),
                          'floor_reference': ParameterValue(LaunchConfiguration('floor_reference'),
                                                            value_type=str),
                          'yolo_model': ParameterValue(LaunchConfiguration('yolo_model'),
                                                       value_type=str),
                          'yolo_conf': ParameterValue(LaunchConfiguration('yolo_conf'),
                                                      value_type=float),
                          'yolo_classes': ParameterValue(LaunchConfiguration('yolo_classes'),
                                                         value_type=str),
                          'yolo_ignore_classes': ParameterValue(
                              LaunchConfiguration('yolo_ignore_classes'), value_type=str),
                          'moving_camera': ParameterValue(LaunchConfiguration('head_tracker'),
                                                          value_type=bool),
                          'reachy_pivot': ParameterValue(LaunchConfiguration('reachy_pivot'),
                                                         value_type=str),
                          'camera_pose_max_age': ParameterValue(
                              LaunchConfiguration('camera_pose_max_age'), value_type=float)}]),
        Node(package='eye_estimation', executable='ekf_node', output='screen', parameters=[params, laser]),
        Node(package='eye_estimation', executable='head_tracker_node', output='screen',
             parameters=[params, {'tags_file': LaunchConfiguration('tags_file')}],
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('head_tracker'), "' == 'true' and '",
                 LaunchConfiguration('tag_follow'), "' != 'true'"]))),
        Node(package='eye_perception', executable='tag_follow_node', output='screen',
             parameters=[{'tags_file': LaunchConfiguration('tags_file')}],
             condition=IfCondition(LaunchConfiguration('tag_follow'))),
        Node(package='eye_planning', executable='planner_node', output='screen',
             parameters=[params, laser, {'require_lidar_clearance': ParameterValue(
                 LaunchConfiguration('require_lidar_clearance'), value_type=bool),
                 'use_lidar': ParameterValue(LaunchConfiguration('planner_lidar'), value_type=bool)}],
             condition=IfCondition(LaunchConfiguration('autonomy'))),
        Node(package='eye_control', executable='controller_node', output='screen',
             parameters=[params, laser, {'controller': LaunchConfiguration('controller'),
                                  'v_cruise': ParameterValue(LaunchConfiguration('v_cruise'),
                                                             value_type=float),
                                  'absolute_fix_timeout': ParameterValue(
                                      LaunchConfiguration('fix_timeout'), value_type=float)}],
             condition=IfCondition(LaunchConfiguration('autonomy'))),
        Node(package='eye_perception', executable='object_goal_node', output='screen',
             parameters=[{'goal_object': ParameterValue(LaunchConfiguration('goal_object'),
                                                        value_type=str)}]),
        Node(package='eye_bringup', executable='field_map_node', output='screen',
             parameters=[laser, {'tags_file': LaunchConfiguration('tags_file'),
                                 'arena_width': ParameterValue(LaunchConfiguration('arena_width'),
                                                               value_type=float),
                                 'arena_height': ParameterValue(LaunchConfiguration('arena_height'),
                                                                value_type=float),
                                 'output_dir': ParameterValue(LaunchConfiguration('field_map_dir'),
                                                              value_type=str),
                                 'margin': ParameterValue(LaunchConfiguration('field_map_margin'),
                                                          value_type=float),
                                 'show_camera': ParameterValue(
                                     LaunchConfiguration('field_map_camera'), value_type=bool),
                                 'port': ParameterValue(LaunchConfiguration('field_map_port'),
                                                        value_type=int),
                                 'host': ParameterValue(LaunchConfiguration('field_map_host'),
                                                        value_type=str),
                                 'drive': ParameterValue(LaunchConfiguration('field_map_drive'),
                                                         value_type=bool)}],
             condition=IfCondition(LaunchConfiguration('field_map'))),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config], output='screen',
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
