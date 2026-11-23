"""The stack on the real robots. SKELETON: not yet run on hardware (workstream A).

Start these first, each in its own terminal:
  1. On the TurtleBot:   ros2 launch turtlebot3_bringup robot.launch.py      -> /odom, /scan, takes /cmd_vel
  2. On the Reachy host: python reachy_bridge/bridge.py                      -> camera frames over a socket

Then:
    ros2 launch eye_bringup robot.launch.py reachy_host:=<reachy-host>

camera_bridge_node connects to bridge.py and publishes /image_raw.
TODO(A) /camera_info and /eye/head_cmd, see camera_bridge_node.py.

The same nodes as sim.launch.py, with perception_node in place of sim_node.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'params.yaml')
    tags = os.path.join(get_package_share_directory('eye_perception'), 'config', 'tags.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='pure_pursuit | feedback_lin'),
        DeclareLaunchArgument('reachy_host', description='hostname or IP of the machine running bridge.py'),

        Node(package='eye_bringup', executable='camera_bridge_node', output='screen',
             parameters=[{'host': LaunchConfiguration('reachy_host')}]),

        Node(package='eye_perception', executable='perception_node', output='screen',
             parameters=[{'tags_file': tags}]),
        Node(package='eye_estimation', executable='ekf_node', output='screen', parameters=[params]),
        Node(package='eye_estimation', executable='head_tracker_node', output='screen',
             parameters=[params]),
        Node(package='eye_planning', executable='planner_node', output='screen',
             parameters=[params]),
        Node(package='eye_control', executable='controller_node', output='screen',
             parameters=[params, {'controller': LaunchConfiguration('controller')}]),
    ])
