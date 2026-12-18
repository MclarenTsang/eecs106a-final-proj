"""ROS wrapper around the costmap and A*.

Subscribes   /eye/obstacle_grid (OccupancyGrid in `world`)   what the eye sees
             /state (Odometry)                               where the robot is
             /goal (PoseStamped)                             RViz "2D Goal Pose", remapped to /goal
             /replan_request (PoseArray in `world`)          from the controller after it got
                                                             stuck: mark these points blocked
                                                             for `mark_lifetime` seconds,
                                                             replan
             /scan (LaserScan)                               LiDAR rays, traced at the scan's
                                                             timestamp into a LidarMap
Publishes    /plan (Path)        a new path whenever the goal changes or the old path is blocked
                                 within 1 m ahead of the robot, or on two cost updates in a row
                                 (astar.replan_due).
                                 An empty path means "no route": the controller stops, and the
                                 log says why and which goal would work (astar.why_no_route).
                                 A path may end short of the goal when the goal is blocked
                                 (inside a keep-out zone or walled off): it runs to the nearest
                                 reachable point, and a better path is published once one opens.
                                 Routes are tried at the normal `margin` first, then at
                                 `tight_margin` (5 cm) for gaps the normal one closes, and for a
                                 goal inside the normal keep-out zone only if that reaches it;
                                 then `goal_margin` (0) within `goal_area` (0.3 m) of the goal,
                                 for object_goal_node's goal 2 cm from the object (route.py).
             /costmap            what the planner is planning on, for RViz
             /lidar_map          the LiDAR layer as occupancy probability, after each scan is added
                                 (ekf_node matches the next scan against it)
"""
import math
from time import monotonic
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from eye_planning.astar import replan_due, why_no_route
from eye_planning.costmap import (
    Grid,
    LidarMap,
    PoseHistory,
    build_cost,
    laser_pose,
    mark,
    marked,
    remember_for,
    unknown_cells,
)
from eye_planning.route import better, plan_route

UPGRADE_PERIOD = 0.5     # s between looks for a better route while driving a degraded one


def seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')
        self.robot_radius = self.declare_parameter('robot_radius', 0.105).value
        self.margin = self.declare_parameter('margin', 0.075).value
        self.tight_margin = self.declare_parameter('tight_margin', 0.05).value
        self.goal_margin = self.declare_parameter('goal_margin', 0.0).value
        self.goal_area = self.declare_parameter('goal_area', 0.3).value
        self.mark_lifetime = self.declare_parameter('mark_lifetime', 30.0).value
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
        self.seen_at = None                 # node time each cell of `memory` was last seen
        # s a cell Reachy can't see right now keeps its last value, like perception's yolo_hold
        self.memory_hold = self.declare_parameter('memory_hold', 20.0).value
        self.lidar = self.last_grid = None
        self.xy = self.goal = self.cells = self.points = self.route = None
        self.strikes = 0
        self.retry_no_path_at = 0.0
        self.upgrade_at = 0.0
        self.zone_margin = self.margin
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
        else:
            self.try_better_route()

    def on_goal(self, msg):
        stamp = seconds(msg.header.stamp)
        if stamp and stamp < self.goal_stamp:
            return
        self.goal_stamp = max(self.goal_stamp, stamp)
        xy = (msg.pose.position.x, msg.pose.position.y)
        if msg.header.frame_id not in ('', self.frame) or not all(map(math.isfinite, xy)):
            self.goal = self.points = self.cells = self.route = None
            stop = Path()
            stop.header.frame_id = self.frame
            stop.header.stamp = self.get_clock().now().to_msg()
            self.plan_pub.publish(stop)
            return
        self.goal = xy
        self.clicked_at = msg.header.stamp
        self.cells = self.route = None
        self.replan('new goal')

    def on_grid(self, msg):
        data = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.memory, self.seen_at = remember_for(self.memory, self.seen_at, data, self.now(),
                                                 self.memory_hold)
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

    def update_costmap(self):
        previous_blocked = self.blocked
        self.blocked, self.cost = self.build_costmap()
        unknown = unknown_cells(self.grid, self.lidar) if self.require_clearance else None
        observed_changed = self.require_clearance and not np.array_equal(self.unknown, unknown)
        self.frontier_changed |= observed_changed
        self.unknown = unknown
        self.publish_costmap(self.last_grid)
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
        else:
            self.try_better_route()

    def now(self):
        """The node clock in seconds, so simulated time works."""
        return seconds(self.get_clock().now().to_msg())

    def build_costmap(self):
        """The keep-out zone at the margin of the route being driven, so replan_due() checks the
        path against the zone it was planned on, and /costmap shows that zone."""
        margin = (self.route.margin if self.route is not None and self.route.points is not None
                  else self.margin)
        self.zone_margin = margin
        return build_cost(self.grid, self.robot_radius, margin, self.k, self.lam,
                          extra=marked(self.marks, self.now(), self.mark_lifetime),
                          lidar=self.lidar)

    def frontier_ready(self):
        return (self.frontier_changed and self.points is not None and
                math.dist(self.xy, self.points[-1]) < 0.12 and
                math.dist(self.points[-1], self.goal) > 1e-9)

    def on_replan_request(self, msg):
        if self.grid is None:
            return
        points = [(p.position.x, p.position.y) for p in msg.poses]
        if points:
            self.marks = mark(self.marks, self.grid, points, self.now())
            self.blocked, self.cost = self.build_costmap()
        self.replan(f'controller stuck, {len(points)} LiDAR points marked')

    def plan_from_here(self):
        return plan_route(self.grid, self.xy, self.goal, robot_radius=self.robot_radius,
                          margin=self.margin, tight_margin=self.tight_margin, k=self.k,
                          lam=self.lam, extra=marked(self.marks, self.now(), self.mark_lifetime),
                          lidar=self.lidar, unknown=self.unknown, goal_margin=self.goal_margin,
                          goal_area=self.goal_area)

    def replan(self, why):
        if self.grid is None or self.xy is None or self.goal is None:
            return
        if why == 'path blocked' or why.startswith('controller stuck,'):
            self.get_logger().info('eve:obstacle_replan')
        self.adopt(self.plan_from_here(), why)

    def try_better_route(self):
        """While driving a route that stops short or squeezes through at the tight margin, look
        again now and then, and switch only to a route that is better."""
        route = self.route
        if (route is None or route.points is None or self.unknown is not None or
                self.grid is None or self.xy is None or self.goal is None or
                (route.reaches_goal and route.margin >= self.margin) or
                monotonic() < self.upgrade_at):
            return
        self.upgrade_at = monotonic() + UPGRADE_PERIOD
        candidate = self.plan_from_here()
        if better(candidate, route):
            self.adopt(candidate, 'a better route opened')

    def adopt(self, route, why):
        """Drive `route`: remember it, publish it, say what kind of route it is."""
        points = route.points
        self.route, self.cells, self.points = route, route.cells, points
        self.blocked, self.cost = route.blocked, route.cost
        self.strikes, self.frontier_changed = 0, False
        # Back off on unchanged grids, while still trying new routes on new evidence.
        self.retry_no_path_at = monotonic() + 0.5 if points is None else 0.0
        self.upgrade_at = monotonic() + UPGRADE_PERIOD
        if route.margin != self.zone_margin and self.last_grid is not None:
            self.zone_margin = route.margin
            self.publish_costmap(self.last_grid)      # show the zone this route was planned on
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
        log = self.get_logger()
        if points is None:
            reason, nearest = why_no_route(self.grid, route.blocked, self.xy, self.goal,
                                           unknown=self.unknown)
            hint = f'. Closest goal it can reach: x={nearest[0]}, y={nearest[1]}' if nearest else ''
            log.warn(f'no route to the goal ({why}): {reason}{hint}', throttle_duration_sec=2.0)
            return
        if route.margin < self.margin:
            log.warn(f'route squeezes through with {100.0 * route.margin:.0f} cm clearance '
                     f'instead of {100.0 * self.margin:.0f} cm ({why})',
                     throttle_duration_sec=2.0)
        if route.reaches_goal:
            log.info(f'planned {len(points)} points ({why})')
        elif self.unknown is not None:
            log.info(f'planned {len(points)} points to the observed frontier ({why})')
        else:
            log.warn(f'the goal is blocked: route stops {100.0 * route.shortfall:.0f} cm short '
                     f'({len(points)} points, {why})', throttle_duration_sec=2.0)

    def publish_lidar_map(self, stamp):
        """The map with this scan in it, stamped with the scan's time so ekf_node can tell."""
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = stamp, self.frame
        msg.info = self.last_grid.info
        msg.data = self.lidar.percent().ravel().tolist()
        self.lidar_map_pub.publish(msg)

    def publish_costmap(self, source):
        out = np.clip((self.cost - 1.0) * 20.0, 0, 99).astype(np.int8)
        out[unknown_cells(self.grid, self.lidar)] = -1
        out[self.blocked] = 100
        msg = OccupancyGrid()
        msg.header = source.header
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
