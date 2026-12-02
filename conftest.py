"""Lets `pytest` at the repo root find every package with no ROS install and no colcon build."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for path in ('src/eye_sim', 'src/eye_control', 'src/eye_estimation', 'src/eye_planning',
             'src/eye_perception', 'src/eye_bringup', 'src/eye_mission',
             'tools', 'reachy_bridge', 'tests'):
    sys.path.insert(0, os.path.join(ROOT, path))
