"""ROS wrapper around the costmap and A*.

Subscribes   /eye/obstacle_grid (OccupancyGrid in `world`)   what the eye sees
             /state (Odometry)                               where the robot is
             /goal (PoseStamped)                             RViz "2D Goal Pose", remapped to /goal
             /replan_request (PoseArray in `world`)          from the controller after it got
                                                             stuck: mark these points blocked
                                                             for the rest of the run, replan
             /scan (LaserScan)                               LiDAR rays, traced at the scan's
                                                             timestamp into a LidarMap
             /eye/target_footprint (PolygonStamped in `world`)  the floor outline of the object
                                                             the mission is driving to. Blocked
                                                             like an obstacle (the LiDAR cannot
                                                             see a low one) until the next
                                                             footprint; an empty one clears it.
Publishes    /plan (Path)        a new path whenever the goal changes or the old path is blocked
                                 within 1 m ahead of the robot, or on two cost updates in a row
                                 (astar.replan_due).
                                 An empty path means "no route": the controller stops.
             /costmap            what the planner is planning on, for RViz. Right after a
                                 footprint it is stamped with the footprint's stamp, so the
                                 mission knows the object is in it before choosing its goal.
             /lidar_map          the LiDAR layer as occupancy probability, after each scan is added
                                 (ekf_node matches the next scan against it)
"""
import math
from time import monotonic
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped, PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from eye_planning.astar import plan, replan_due
from eye_planning.costmap import (
    Grid,
    LidarMap,
    PoseHistory,
    build_cost,
    fill_polygon,
    laser_pose,
    mark,
    remember,
    unknown_cells,
)


def seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')
        self.robot_radius = self.declare_parameter('robot_radius', 0.105).value
        self.margin = self.declare_parameter('margin', 0.075).value
        self.k = self.declare_parameter('k', 3.0).value
        self.lam = self.declare_parameter('lam', 0.08).value
        self.use_lidar = self.declare_parameter('use_lidar', True).value
        self.require_clearance = self.declare_parameter('require_lidar_clearance', False).value
        self.laser_extrinsic = tuple(self.declare_parameter(f'laser_{axis}', 0.0).value
                                     for axis in ('x', 'y', 'yaw'))
        self.pose_history = PoseHistory()
        self.pending_scans = deque(maxlen=20)
        self.last_mapped_scan = -math.inf
        self.unknown = None
        self.frontier_changed = False
        self.memory = self.grid = self.blocked = self.cost = self.marks = None
        self.target = None                   # the mission's object outline, [(x, y)] in W
        self.lidar = self.last_grid = None
        self.xy = self.goal = self.cells = self.points = None
        self.strikes = 0
        self.retry_no_path_at = 0.0
        self.frame = 'world'
        self.goal_stamp = 0.0
        self.clicked_at = None

        self.plan_pub = self.create_publisher(Path, '/plan', 10)
        self.plan_goal_pub = self.create_publisher(PoseStamped, '/eye/plan_goal', 10)
        self.costmap_pub = self.create_publisher(OccupancyGrid, '/costmap', 10)
        self.lidar_map_pub = self.create_publisher(OccupancyGrid, '/lidar_map', 10)
        self.create_subscription(OccupancyGrid, '/eye/obstacle_grid', self.on_grid, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(PoseStamped, '/goal', self.on_goal, 10)
        self.create_subscription(PoseArray, '/replan_request', self.on_replan_request, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PolygonStamped, '/eye/target_footprint', self.on_target, 10)

    def on_state(self, msg):
        first = self.xy is None
        xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        stamp = seconds(msg.header.stamp)
        self.pose_history.add(stamp, (*xy, yaw))
        if stamp == self.pose_history.stamps[-1]:
            self.xy = xy
        if first:
            self.replan('first pose')
        self.process_scans()
        if self.frontier_ready():
            self.replan('new observations near the end of the known route')

    def on_goal(self, msg):
        stamp = seconds(msg.header.stamp)
        if stamp and stamp < self.goal_stamp:
            return
        self.goal_stamp = max(self.goal_stamp, stamp)
        xy = (msg.pose.position.x, msg.pose.position.y)
        if msg.header.frame_id not in ('', self.frame) or not all(map(math.isfinite, xy)):
            self.goal = self.points = self.cells = None
            stop = Path()
            stop.header.frame_id = self.frame
            stop.header.stamp = self.get_clock().now().to_msg()
            self.plan_pub.publish(stop)
            return
        self.goal = xy
        self.clicked_at = msg.header.stamp
        self.cells = None
        self.replan('new goal')

    def on_grid(self, msg):
        data = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.memory = remember(self.memory, data)
        self.grid = Grid(self.memory, msg.info.resolution,
                         (msg.info.origin.position.x, msg.info.origin.position.y))
        self.frame = msg.header.frame_id
        self.last_grid = msg
        if self.use_lidar and (self.lidar is None or self.lidar.shape != data.shape):
            self.lidar = LidarMap(data.shape, msg.info.resolution,
                                  (msg.info.origin.position.x, msg.info.origin.position.y))
        self.update_costmap()

    def on_scan(self, msg):
        """Use a state at capture time, waiting for the next state if necessary."""
        if (self.lidar is None or not len(msg.ranges) or
                not math.isfinite(msg.angle_min) or not 0.0 <= msg.range_min < msg.range_max < math.inf or
                not math.isfinite(msg.angle_increment) or not msg.angle_increment):
            return
        self.pending_scans.append((seconds(msg.header.stamp), msg))
        self.process_scans()

    def process_scans(self):
        if not self.pending_scans or not self.pose_history.stamps:
            return
        scans = sorted(self.pending_scans, key=lambda item: item[0])
        self.pending_scans.clear()
        for stamp, msg in scans:
            if stamp <= self.last_mapped_scan:
                continue
            if stamp > self.pose_history.stamps[-1]:
                self.pending_scans.append((stamp, msg))
                continue
            pose = self.pose_history.at(stamp)
            if pose is None:
                continue
            self.lidar.update(laser_pose(pose, self.laser_extrinsic), msg.ranges,
                              msg.angle_increment, msg.range_min, msg.range_max, msg.angle_min)
            self.last_mapped_scan = stamp
            self.publish_lidar_map(msg.header.stamp)
            self.update_costmap()

    def on_target(self, msg):
        """The mission's object: block its outline, then republish the costmap with its stamp."""
        if msg.header.frame_id not in ('', self.frame):
            self.get_logger().warn(f'ignored a target footprint in {msg.header.frame_id!r}',
                                   throttle_duration_sec=2.0)
            return
        points = [(p.x, p.y) for p in msg.polygon.points]
        self.target = points if len(points) >= 3 else None
        if self.grid is not None:
            self.update_costmap(stamp=msg.header.stamp)

    def extra(self):
        """Cells blocked on top of the eye's grid: stuck marks and the mission's object."""
        if self.target is None:
            return self.marks
        target = fill_polygon(self.grid, self.target)
        return target if self.marks is None else self.marks | target

    def update_costmap(self, stamp=None):
        previous_blocked = self.blocked
        self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                             self.k, self.lam, extra=self.extra(), lidar=self.lidar)
        unknown = unknown_cells(self.grid, self.lidar) if self.require_clearance else None
        observed_changed = self.require_clearance and not np.array_equal(self.unknown, unknown)
        self.frontier_changed |= observed_changed
        self.unknown = unknown
        self.publish_costmap(self.last_grid, stamp)
        if self.cells is None:
            if (monotonic() >= self.retry_no_path_at or observed_changed or
                    not np.array_equal(previous_blocked, self.blocked)):
                self.replan('no path yet')
            return
        blocked = self.blocked if self.unknown is None else self.blocked | self.unknown
        due, self.strikes = replan_due(self.grid, blocked, self.points, self.xy, self.strikes)
        if self.frontier_ready():
            self.replan('new observations near the end of the known route')
        elif due:
            self.replan('path blocked')

    def frontier_ready(self):
        return (self.frontier_changed and self.points is not None and
                math.dist(self.xy, self.points[-1]) < 0.12 and
                math.dist(self.points[-1], self.goal) > 1e-9)

    def on_replan_request(self, msg):
        if self.grid is None:
            return
        points = [(p.position.x, p.position.y) for p in msg.poses]
        if points:
            self.marks = mark(self.marks, self.grid, points)
            self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                                 self.k, self.lam, extra=self.extra(),
                                                 lidar=self.lidar)
        self.replan(f'controller stuck, {len(points)} LiDAR points marked')

    def replan(self, why):
        if self.grid is None or self.xy is None or self.goal is None:
            return
        self.cells, points = plan(self.grid, self.blocked, self.cost, self.xy, self.goal,
                                  unknown=self.unknown)
        self.points, self.strikes, self.frontier_changed = points, 0, False
        # Back off on unchanged grids, while still trying new routes on new evidence.
        self.retry_no_path_at = monotonic() + 0.5 if points is None else 0.0
        msg = Path()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        # A different machine (or a simulator step) may be a few ms ahead.
        # The controller must be able to order this route after its own click.
        if self.clicked_at is not None and seconds(msg.header.stamp) < seconds(self.clicked_at):
            msg.header.stamp = self.clicked_at
        for x, y in points or []:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        if msg.poses:
            requested = PoseStamped()
            requested.header = msg.header
            requested.pose.position.x, requested.pose.position.y = self.goal
            requested.pose.orientation.w = 1.0
            self.plan_goal_pub.publish(requested)
        self.plan_pub.publish(msg)
        if points is None:
            self.get_logger().warn(f'no route to the goal ({why})', throttle_duration_sec=2.0)
        elif math.dist(points[-1], self.goal) > 1e-9:
            self.get_logger().info(f'planned {len(points)} points to the observed frontier ({why})')
        else:
            self.get_logger().info(f'planned {len(points)} points ({why})')

    def publish_lidar_map(self, stamp):
        """The map with this scan in it, stamped with the scan's time so ekf_node can tell."""
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = stamp, self.frame
        msg.info = self.last_grid.info
        msg.data = self.lidar.percent().ravel().tolist()
        self.lidar_map_pub.publish(msg)

    def publish_costmap(self, source, stamp=None):
        out = np.clip((self.cost - 1.0) * 20.0, 0, 99).astype(np.int8)
        out[unknown_cells(self.grid, self.lidar)] = -1
        out[self.blocked] = 100
        msg = OccupancyGrid()
        msg.header = source.header
        if stamp is not None:
            msg.header = type(source.header)()
            msg.header.frame_id, msg.header.stamp = source.header.frame_id, stamp
        msg.info = source.info
        msg.data = out.ravel().tolist()
        self.costmap_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(PlannerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
