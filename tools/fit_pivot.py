"""Find where Reachy's head turns around (reachy_pivot), from the camera poses.

    python3 tools/fit_pivot.py          # in a sourced ROS 2 terminal, with robot.launch.py running

When the anchor goes out of view, perception_node keeps the camera pose by turning the last one
about this point by however far the head has moved. Without it the camera pose goes stale after
camera_pose_max_age and the head tracker loses the robot every time it turns.

What it does: sweeps the head +-20 deg around where it points now for 40 s, collects
/eye/camera_pose (only published when an anchor is in view), and fits the circle the camera
moves on. Prints the centre, to pass as reachy_pivot:=x,y.

The head moves! Stop the head tracker / tag follower first (both send /eye/head_cmd) and keep an
anchor in view. Run it again whenever Reachy or the anchors move.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from std_msgs.msg import Float64

SWEEP = math.radians(20.0)
PERIOD = 20.0
DURATION = 40.0


def heading(q):
    """Direction the camera looks (its body x axis) in the floor plane, rad."""
    return math.atan2(2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.y * q.y + q.z * q.z))


def fit(xs, ys, yaws):
    """Centre (x, y), radius and rms error of a camera turning about a vertical axis.

    Camera position = centre + R(yaw) @ (a, b), linear in (centre, a, b).
    """
    c, s = np.cos(yaws), np.sin(yaws)
    n = len(yaws)
    A = np.zeros((2 * n, 4))
    b = np.zeros(2 * n)
    A[0::2] = np.column_stack([np.ones(n), np.zeros(n), c, -s])
    A[1::2] = np.column_stack([np.zeros(n), np.ones(n), s, c])
    b[0::2], b[1::2] = xs, ys
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    rms = math.sqrt(np.mean((A @ x - b) ** 2))
    return x[0], x[1], math.hypot(x[2], x[3]), rms


def main():
    rclpy.init()
    node = rclpy.create_node('fit_pivot')
    poses, yaw = [], []
    node.create_subscription(PoseStamped, '/eye/camera_pose', lambda m: poses.append(
        (m.pose.position.x, m.pose.position.y, heading(m.pose.orientation))), 10)
    node.create_subscription(Vector3Stamped, '/eye/head_yaw', lambda m: yaw.append(m.vector.z), 10)
    pub = node.create_publisher(Float64, '/eye/head_cmd', 10)
    while not yaw:
        rclpy.spin_once(node, timeout_sec=0.5)
    centre = yaw[-1]
    print(f'head at {math.degrees(centre):.0f} deg, sweeping +-{math.degrees(SWEEP):.0f} deg')
    start = time.time()
    try:
        while time.time() - start < DURATION:
            t = time.time() - start
            pub.publish(Float64(data=centre + SWEEP * math.sin(2 * math.pi * t / PERIOD)))
            end = time.time() + 0.1
            while time.time() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        pub.publish(Float64(data=centre))
    if len(poses) < 10:
        print(f'only {len(poses)} camera poses: keep an anchor in view and try again')
        return
    P = np.array(poses)
    yaws = np.unwrap(P[:, 2])
    span = math.degrees(yaws.max() - yaws.min())
    x, y, r, rms = fit(P[:, 0], P[:, 1], yaws)
    print(f'{len(P)} poses over {span:.0f} deg of turn: radius {r:.3f} m, rms {rms:.3f} m')
    if span < 8:
        print('not much turn while the anchor was in view: the fit is rough')
    print(f'reachy_pivot:={x:.3f},{y:.3f}')
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
