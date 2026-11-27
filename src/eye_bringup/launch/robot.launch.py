"""The stack on the real robots. SKELETON: not yet run on hardware (workstream A).

Start these first, each in its own terminal:
  1. On the TurtleBot:   ros2 launch turtlebot3_bringup robot.launch.py      -> /odom, /scan, takes /cmd_vel
  2. On the Reachy host: python reachy_bridge/bridge.py                      -> camera frames over a socket
  3. TODO(A) a ROS node that reads the bridge socket and publishes /image_raw and /camera_info,
     and forwards /eye/head_cmd to the bridge. See reachy_bridge/README.md.

Then:
    ros2 launch eye_bringup robot.launch.py            # add rviz:=true to open RViz

The same nodes as sim.launch.py, with perception_node in place of sim_node.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'params.yaml')
    tags = os.path.join(get_package_share_directory('eye_perception'), 'config', 'tags.yaml')
    rviz_config = os.path.join(get_package_share_directory('eye_bringup'), 'rviz', 'eye.rviz')

    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='pure_pursuit | feedback_lin'),
        DeclareLaunchArgument('rviz', default_value='false', description='open RViz'),

        Node(package='eye_perception', executable='perception_node', output='screen',
             parameters=[{'tags_file': tags}]),
        Node(package='eye_estimation', executable='ekf_node', output='screen', parameters=[params]),
        Node(package='eye_estimation', executable='head_tracker_node', output='screen',
             parameters=[params, {'tags_file': tags}]),
        Node(package='eye_planning', executable='planner_node', output='screen',
             parameters=[params]),
        Node(package='eye_control', executable='controller_node', output='screen',
             parameters=[params, {'controller': LaunchConfiguration('controller')}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config], output='screen',
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
