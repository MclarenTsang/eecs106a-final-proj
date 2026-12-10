#!/usr/bin/env python3
"""Short, slow drive test over /cmd_vel, to check commands reach the TurtleBot's wheels.

Run it in a ROS shell on the base station (ROS_DOMAIN_ID=106, Zenoh bridge up), with someone at
the robot ready to lift it:

    python3 tools/turtlebot/cmd_vel_test.py                  # 0.05 m/s for 1 s, about 5 cm
    python3 tools/turtlebot/cmd_vel_test.py --speed 0.08 --seconds 2
    python3 tools/turtlebot/cmd_vel_test.py --check          # the checks only, sends nothing

It waits for /odom and a /cmd_vel subscriber, drives straight, sends stops, then prints how far
odometry and the wheel encoders (/joint_states) say the robot went. Nothing else may be publishing
/cmd_vel (close keyboard drivers; launch the stack with autonomy:=false or not at all).
"""
import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

MAX_SPEED = 0.1    # m/s
MAX_SECONDS = 3.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--speed', type=float, default=0.05, help=f'm/s, at most {MAX_SPEED}')
    ap.add_argument('--seconds', type=float, default=1.0, help=f'at most {MAX_SECONDS}')
    ap.add_argument('--check', action='store_true', help='run the checks, send nothing')
    args = ap.parse_args()
    if not (0 < abs(args.speed) <= MAX_SPEED and 0 < args.seconds <= MAX_SECONDS):
        sys.exit(f'speed must be within +-{MAX_SPEED} m/s and seconds within (0, {MAX_SECONDS}]')

    rclpy.init()
    node = Node('cmd_vel_test')
    state = {}

    def on_odom(m):
        state['pos'] = (m.pose.pose.position.x, m.pose.pose.position.y)
        state['v'] = m.twist.twist.linear.x
        state['peak'] = max(state.get('peak', 0.0), abs(m.twist.twist.linear.x))

    def on_joints(m):
        state['wheels'] = list(m.position)

    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    node.create_subscription(JointState, '/joint_states', on_joints, qos_profile_sensor_data)
    pub = node.create_publisher(Twist, '/cmd_vel', 10)

    def spin(seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    spin(5.0)   # discovery through the Zenoh bridges takes a second or two
    if 'pos' not in state:
        sys.exit('no /odom in 5 s: is the Zenoh bridge up, and ROS_DOMAIN_ID=106?')
    if pub.get_subscription_count() < 1:
        sys.exit('nothing subscribes to /cmd_vel: the bridge is listen-only, or the driver is down')
    others = node.count_publishers('/cmd_vel') - 1
    if others > 0:
        sys.exit(f'{others} other /cmd_vel publisher(s) running: stop them first')

    start, wheels0 = state['pos'], state.get('wheels')
    state['peak'] = 0.0
    print(f'start odom {start}, wheels {wheels0}, /cmd_vel subscribers {pub.get_subscription_count()}')
    if args.check:
        print('checks passed; --check sends nothing')
        return
    go, stop = Twist(), Twist()
    go.linear.x = args.speed
    try:
        end = time.time() + args.seconds
        while time.time() < end:
            pub.publish(go)
            spin(0.05)
    finally:
        for _ in range(20):   # 1 s of stops, in case some are lost on Wi-Fi
            pub.publish(stop)
            spin(0.05)
    spin(1.5)
    moved = math.dist(start, state['pos'])
    print(f'end odom {state["pos"]}, wheels {state.get("wheels")}')
    print(f'moved {moved:.3f} m (expected about {abs(args.speed) * args.seconds:.3f}), '
          f'peak odom speed {state["peak"]:.3f} m/s, now {state["v"]:.3f} m/s')
    if moved < 0.005:
        print('NO MOTION: see docs/turtlebot.md, "If the robot does not move"')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
