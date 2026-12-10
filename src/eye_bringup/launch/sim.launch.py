"""The whole stack against the simulator. No hardware needed.

    ros2 launch eye_bringup sim.launch.py
    ros2 launch eye_bringup sim.launch.py scenario:=replan controller:=feedback_lin
    ros2 launch eye_bringup sim.launch.py eye_mode:=commanded      # use head_tracker_node
    ros2 launch eye_bringup sim.launch.py rviz:=true               # open RViz
    ros2 launch eye_bringup sim.launch.py scenario:=search auto_goal:=false goal_object:=bottle
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = os.path.join(get_package_share_directory('eye_bringup'), 'config', 'params.yaml')
    tags = os.path.join(get_package_share_directory('eye_perception'), 'config', 'tags.yaml')
    rviz_config = os.path.join(get_package_share_directory('eye_bringup'), 'rviz', 'eye.rviz')
    scenario = LaunchConfiguration('scenario')
    eye_mode = LaunchConfiguration('eye_mode')

    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='realistic',
                              description='floor | realistic | replan | occlusion | low_camera '
                                          '| stuck | hidden_box | crowded | search'),
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='pure_pursuit | feedback_lin'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('eye_mode', default_value='scenario',
                              description='scenario | fixed | auto | commanded'),
        DeclareLaunchArgument('eye_height', default_value='-1.0',
                              description='camera height in m; below 0 keeps the scenario value'),
        DeclareLaunchArgument('rviz', default_value='false', description='open RViz'),
        DeclareLaunchArgument('goal_object', default_value='',
                              description='label to drive to (for example bottle); empty waits '
                                          'for one on /eye/goal_object'),
        DeclareLaunchArgument('auto_goal', default_value='true',
                              description="send the scenario's own goal at start; false when "
                                          'searching for an object'),

        Node(package='eye_sim', executable='sim_node', output='screen', parameters=[{
            'scenario': scenario,
            'wait_for_stack': True,
            'auto_goal': ParameterValue(LaunchConfiguration('auto_goal'), value_type=bool),
            'seed': ParameterValue(LaunchConfiguration('seed'), value_type=int),
            'eye_mode': eye_mode,
            'eye_height': ParameterValue(LaunchConfiguration('eye_height'), value_type=float),
        }]),
        Node(package='eye_estimation', executable='ekf_node', output='screen', parameters=[params]),
        Node(package='eye_planning', executable='planner_node', output='screen',
             parameters=[params]),
        Node(package='eye_control', executable='controller_node', output='screen',
             parameters=[params, {'controller': LaunchConfiguration('controller')}]),
        Node(package='eye_perception', executable='object_goal_node', output='screen',
             parameters=[{'goal_object': ParameterValue(LaunchConfiguration('goal_object'),
                                                        value_type=str)}]),
        Node(package='eye_estimation', executable='head_tracker_node', output='screen',
             parameters=[params, {'tags_file': tags}],
             condition=IfCondition(PythonExpression(["'", eye_mode, "' == 'commanded'"]))),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config], output='screen',
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
