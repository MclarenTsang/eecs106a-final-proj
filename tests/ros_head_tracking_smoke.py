"""Verify that the commanded head tracker and ROS navigation reach the Realistic goal."""
import math
import os
import signal
import subprocess
import tempfile
import time

import rclpy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64

from eye_sim.scenarios import SCENARIOS


def main():
    os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')
    rclpy.init()
    node = rclpy.create_node('head_tracking_smoke')
    goal = SCENARIOS['realistic']['goal']
    distance = math.inf
    commands = 0

    def on_truth(msg):
        nonlocal distance
        pose = msg.pose.pose.position
        distance = math.dist((pose.x, pose.y), goal)

    def on_head_cmd(_msg):
        nonlocal commands
        commands += 1

    node.create_subscription(Odometry, '/sim/ground_truth', on_truth, 3)
    node.create_subscription(Float64, '/eye/head_cmd', on_head_cmd, 3)
    with tempfile.TemporaryFile(mode='w+t') as log:
        launch = subprocess.Popen(
            ['ros2', 'launch', 'eye_bringup', 'sim.launch.py',
             'scenario:=realistic', 'eye_mode:=commanded'],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 95.0
            while time.monotonic() < deadline and launch.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.15)
                if commands > 20 and distance < 0.1:
                    print(f'Commanded tracking reached the goal within {distance:.3f} m '
                          f'after {commands} head commands.')
                    return
            log.seek(0)
            print(log.read())
            raise RuntimeError(f'Commanded tracking stalled {distance:.3f} m from the goal '
                               f'after {commands} head commands.')
        finally:
            if launch.poll() is None:
                os.killpg(launch.pid, signal.SIGINT)
                try:
                    launch.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(launch.pid, signal.SIGKILL)
                    launch.wait()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
