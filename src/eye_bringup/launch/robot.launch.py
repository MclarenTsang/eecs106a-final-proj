"""The stack on the real robots. SKELETON: not yet run on hardware (workstream A).

Start these first, each in its own terminal:
  1. On the TurtleBot:   ros2 launch turtlebot3_bringup robot.launch.py      -> /odom, /scan, takes /cmd_vel
  2. On the Reachy host: python reachy_bridge/bridge.py                      -> camera frames over a socket
  3. TODO(A) a ROS node that reads the bridge socket and publishes /image_raw and /camera_info,
     and forwards /eye/head_cmd to the bridge. See reachy_bridge/README.md.

Then:
    ros2 launch eye_bringup robot.launch.py

The same nodes as sim.launch.py, with perception_node in place of sim_node.

Every node here runs with config/fastdds_shm.xml (big shared-memory segments), unless
FASTRTPS_DEFAULT_PROFILES_FILE is already set. With Humble's defaults, raw 720p images
lose about two frames in three between nodes on the same machine; see that file. The
bridge's ROS node (step 3) needs the same setting if it isn't started from here.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'params.yaml')
    fastdds = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'fastdds_shm.xml')
    tags = os.path.join(get_package_share_directory('eye_perception'), 'config', 'tags.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='pure_pursuit | feedback_lin'),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                               EnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', default_value=fastdds)),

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
