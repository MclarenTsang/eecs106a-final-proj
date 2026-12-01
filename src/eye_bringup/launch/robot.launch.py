"""Start the navigation stack, optionally with the Reachy TCP client and RViz.

The TurtleBot driver must already publish /odom and /scan and accept /cmd_vel.
See docs/setup.md for the fixed-head startup and hardware checks.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def reachy_client(context):
    host = LaunchConfiguration('reachy_host').perform(context)
    if not host:
        return []
    return [Node(package='eye_bringup', executable='reachy_bridge_node', output='screen',
                 parameters=[{'host': ParameterValue(host, value_type=str),
                              'camera_file': LaunchConfiguration('camera_file')}])]


def generate_launch_description():
    params = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'params.yaml')
    perception_config = os.path.join(get_package_share_directory('eye_perception'), 'config')
    tags = os.path.join(perception_config, 'tags.yaml')
    camera = os.path.join(perception_config, 'camera.yaml')
    dds = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'fastdds_shm.xml')
    rviz_config = os.path.join(get_package_share_directory('eye_bringup'), 'rviz', 'eye.rviz')

    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='pure_pursuit | feedback_lin'),
        DeclareLaunchArgument('rviz', default_value='false', description='open RViz'),
        DeclareLaunchArgument('reachy_host', default_value='',
                              description='Reachy TCP bridge host, or empty for external image topics'),
        DeclareLaunchArgument('camera_file', default_value=camera),
        DeclareLaunchArgument('tags_file', default_value=tags),
        DeclareLaunchArgument('head_tracker', default_value='false'),
        DeclareLaunchArgument('reachy_pivot', default_value='',
                              description='Measured world x,y of the Reachy pan axis'),
        DeclareLaunchArgument('arena_width', default_value='2.0'),
        DeclareLaunchArgument('arena_height', default_value='1.5'),
        DeclareLaunchArgument('floor_reference', default_value='',
                              description='Empty-arena colour reference image for tag-free mapping'),
        DeclareLaunchArgument('v_cruise', default_value='0.08'),
        DeclareLaunchArgument('require_lidar_clearance', default_value='false'),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                               os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE', dds)),
        OpaqueFunction(function=reachy_client),

        Node(package='eye_perception', executable='perception_node', output='screen',
             parameters=[{'tags_file': LaunchConfiguration('tags_file'),
                          'arena_width': ParameterValue(LaunchConfiguration('arena_width'),
                                                        value_type=float),
                          'arena_height': ParameterValue(LaunchConfiguration('arena_height'),
                                                         value_type=float),
                          'floor_reference': ParameterValue(LaunchConfiguration('floor_reference'),
                                                            value_type=str),
                          'moving_camera': ParameterValue(LaunchConfiguration('head_tracker'),
                                                          value_type=bool),
                          'reachy_pivot': ParameterValue(LaunchConfiguration('reachy_pivot'),
                                                         value_type=str)}]),
        Node(package='eye_estimation', executable='ekf_node', output='screen', parameters=[params]),
        Node(package='eye_estimation', executable='head_tracker_node', output='screen',
             parameters=[params, {'tags_file': LaunchConfiguration('tags_file')}],
             condition=IfCondition(LaunchConfiguration('head_tracker'))),
        Node(package='eye_planning', executable='planner_node', output='screen',
             parameters=[params, {'require_lidar_clearance': ParameterValue(
                 LaunchConfiguration('require_lidar_clearance'), value_type=bool)}]),
        Node(package='eye_control', executable='controller_node', output='screen',
             parameters=[params, {'controller': LaunchConfiguration('controller'),
                                  'v_cruise': ParameterValue(LaunchConfiguration('v_cruise'),
                                                             value_type=float)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config], output='screen',
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
