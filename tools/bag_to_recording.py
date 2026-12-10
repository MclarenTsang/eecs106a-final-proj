"""Turn a ROS 2 bag into a recording that tools/replay.py plays. Needs a ROS 2 Humble install.

    ros2 bag record -o run1 /odom /scan /eye/robot_fix /eye/obstacle_grid /cmd_vel /goal \
        /sim/ground_truth                                   # on the base station, during a run
    python3 tools/bag_to_recording.py run1 run1.npz
    python tools/replay.py run1.npz --plot run1.png         # any laptop, no ROS

Any of the topics may be missing. With only /odom and /scan (raw teleop data,
A5) the replay runs on odometry alone.

Times: arrival time is the bag's receive time. Fix and grid `stamp`s come from
their headers, so they are only comparable with arrival times if the machine
that stamped them shares the base station's clock (run chrony, or stamp on the
base station). Both are stored relative to the first message in the bag.

UNTESTED on a real bag until the first data drop (A5). Tested path: the
recording format itself, via run_sim.py --record (tests/test_replay.py).
"""
import argparse
import glob
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from recording import Recording  # noqa: E402

TOPICS = ('/odom', '/scan', '/eye/robot_fix', '/eye/obstacle_grid', '/cmd_vel', '/goal',
          '/sim/ground_truth', '/state', '/lidar_map', '/eye/camera_pose')


def yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def nanoseconds(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def read_bag(bag_dir):
    """Yield (topic, message, receive time in ns) for our topics, in bag order. Needs ROS."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    storage = 'mcap' if glob.glob(os.path.join(bag_dir, '*.mcap')) else 'sqlite3'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id=storage),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()
             if t.name in TOPICS}
    while reader.has_next():
        topic, raw, t_ns = reader.read_next()
        if topic in types:
            yield topic, deserialize_message(raw, types[topic]), t_ns


def convert(bag_dir):
    name = os.path.basename(os.path.normpath(bag_dir))
    return convert_messages(read_bag(bag_dir), source=f'bag {name}')


def convert_messages(messages, source='bag'):
    """Build a Recording from (topic, message, receive time in ns). No ROS needed."""
    rec = Recording(meta=dict(source=source))
    t0 = None
    scan_geometry = grid_geometry = None
    last_goal_stamp = 0
    for topic, msg, t_ns in messages:
        if topic not in TOPICS:
            continue
        if t0 is None:
            t0 = t_ns
        t = (t_ns - t0) * 1e-9
        if topic != '/cmd_vel':
            source_ns = nanoseconds(msg.header.stamp)
            capture = (source_ns - t0) * 1e-9

        if topic == '/odom':
            p = msg.pose.pose
            rec.add('odom', t, stamp=capture,
                    pose=(p.position.x, p.position.y, yaw(p.orientation)),
                    twist=(msg.twist.twist.linear.x, msg.twist.twist.angular.z))
        elif topic == '/sim/ground_truth':
            p = msg.pose.pose
            rec.add('truth', t, pose=(p.position.x, p.position.y, yaw(p.orientation)))
        elif topic == '/eye/camera_pose':
            p = msg.pose.position
            rec.add('camera', t, pose=(p.x, p.y, yaw(msg.pose.orientation)))   # body x is the view
        elif topic == '/state':
            p = msg.pose.pose
            rec.add('state', t, stamp=capture,
                    pose=(p.position.x, p.position.y, yaw(p.orientation)))
        elif topic == '/scan':
            geometry = (len(msg.ranges), msg.angle_min, msg.angle_increment, msg.range_min,
                        msg.range_max, msg.header.frame_id)
            if scan_geometry is not None and geometry != scan_geometry:
                raise ValueError('scan geometry changed during the bag; split by sensor configuration')
            scan_geometry = geometry
            rec.scan_angle_min, rec.scan_angle_increment = msg.angle_min, msg.angle_increment
            rec.scan_range_min, rec.scan_range_max = msg.range_min, msg.range_max
            # Retain every driver value. The same live map, ICP and safety code decides
            # what constitutes a hit, a clear beam or an invalid reading on replay.
            rec.add('scan', t, ranges=np.array(msg.ranges, dtype=np.float32),
                    stamp=capture)
        elif topic == '/eye/robot_fix':
            p = msg.pose.pose
            c = np.asarray(msg.pose.covariance).reshape(6, 6)[np.ix_((0, 1, 5), (0, 1, 5))]
            rec.add('fix', t, stamp=capture,
                    pose=(p.position.x, p.position.y, yaw(p.orientation)), cov=c)
        elif topic in ('/eye/obstacle_grid', '/lidar_map'):
            info = msg.info
            origin = (float(info.origin.position.x), float(info.origin.position.y))
            geometry = (info.width, info.height, info.resolution, origin, msg.header.frame_id)
            if grid_geometry is not None and geometry != grid_geometry:
                raise ValueError('grid changed size, resolution, origin or frame during the bag')
            grid_geometry = geometry
            rec.grid_resolution, rec.grid_origin = float(info.resolution), origin
            data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
            rec.add('grid' if topic == '/eye/obstacle_grid' else 'lidar_map', t,
                    stamp=capture, data=data)
        elif topic == '/cmd_vel':
            rec.add('cmd', t, cmd=(msg.linear.x, msg.angular.z))
        elif topic == '/goal':
            if source_ns and source_ns < last_goal_stamp:
                continue
            last_goal_stamp = max(source_ns, last_goal_stamp)
            xy = [msg.pose.position.x, msg.pose.position.y]
            valid = msg.header.frame_id in ('', 'world') and np.isfinite(xy).all()
            rec.meta['goal'] = xy if valid else None
            rec.add('goal', t, xy=xy if valid else [np.nan, np.nan])
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('bag', help='bag directory from ros2 bag record')
    parser.add_argument('out', help='.npz file to write')
    args = parser.parse_args()
    rec = convert(args.bag)
    rec.save(args.out)
    print(f"{args.out}: " + ', '.join(f'{rec.count(s)} {s}' for s in
                                      ('odom', 'scan', 'fix', 'grid', 'cmd', 'goal', 'state',
                                       'lidar_map', 'truth', 'camera')))


if __name__ == '__main__':
    main()
