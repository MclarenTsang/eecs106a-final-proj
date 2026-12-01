"""ROS wrapper around the costmap and A*.

Subscribes   /eye/obstacle_grid (OccupancyGrid in `world`)   what the eye sees
             /state (Odometry)                               where the robot is
             /goal (PoseStamped)                             RViz "2D Goal Pose", remapped to /goal
             /replan_request (PoseArray in `world`)          from the controller after it got
                                                             stuck: mark these points blocked
                                                             for the rest of the run, replan
             /scan (LaserScan)                               LiDAR rays, traced from the latest
                                                             /state into a LidarMap
Publishes    /plan (Path)        a new path whenever the goal changes or the old path is blocked
                                 within 1 m ahead of the robot, or on two cost updates in a row
                                 (astar.replan_due).
                                 An empty path means "no route": the controller stops.
             /costmap            what the planner is planning on, for RViz
             /lidar_map          the LiDAR layer as occupancy probability, after each scan is added
                                 (ekf_node matches the next scan against it)
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from eye_planning.astar import plan, replan_due
from eye_planning.costmap import Grid, LidarMap, build_cost, mark, remember, unknown_cells


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')
        self.robot_radius = self.declare_parameter('robot_radius', 0.105).value
        self.margin = self.declare_parameter('margin', 0.075).value
        self.k = self.declare_parameter('k', 3.0).value
        self.lam = self.declare_parameter('lam', 0.08).value
        self.use_lidar = self.declare_parameter('use_lidar', True).value
        self.require_clearance = self.declare_parameter('require_lidar_clearance', False).value
        self.unknown = None
        self.memory = self.grid = self.blocked = self.cost = self.marks = None
        self.lidar = self.last_grid = None
        self.xy = self.yaw = self.goal = self.cells = self.points = None
        self.strikes = 0
        self.frame = 'world'

        self.plan_pub = self.create_publisher(Path, '/plan', 10)
        self.costmap_pub = self.create_publisher(OccupancyGrid, '/costmap', 10)
        self.lidar_map_pub = self.create_publisher(OccupancyGrid, '/lidar_map', 10)
        self.create_subscription(OccupancyGrid, '/eye/obstacle_grid', self.on_grid, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(PoseStamped, '/goal', self.on_goal, 10)
        self.create_subscription(PoseArray, '/replan_request', self.on_replan_request, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)

    def on_state(self, msg):
        first = self.xy is None
        self.xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        if first:
            self.replan('first pose')

    def on_goal(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y)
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
        """Add the scan to the LiDAR map at the latest /state (LiDAR offset 0) and re-plan on it."""
        if (self.lidar is None or self.xy is None or not msg.ranges or
                not math.isfinite(msg.angle_increment) or not msg.angle_increment):
            return
        self.lidar.update((*self.xy, self.yaw), np.asarray(msg.ranges, dtype=float),
                          msg.angle_increment, msg.range_min, msg.range_max, msg.angle_min)
        self.publish_lidar_map(msg.header.stamp)
        self.update_costmap()

    def update_costmap(self):
        self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                             self.k, self.lam, extra=self.marks, lidar=self.lidar)
        unknown = unknown_cells(self.grid, self.lidar) if self.require_clearance else None
        seen_changed = self.require_clearance and not np.array_equal(self.unknown, unknown)
        self.unknown = unknown
        self.publish_costmap(self.last_grid)
        if self.cells is None:
            self.replan('no path yet')
            return
        blocked = self.blocked if self.unknown is None else self.blocked | self.unknown
        due, self.strikes = replan_due(self.grid, blocked, self.points, self.xy, self.strikes)
        if (seen_changed and math.dist(self.xy, self.points[-1]) < 0.12 and
                math.dist(self.points[-1], self.goal) > self.grid.resolution):
            self.replan('new observations near the end of the known route')
        elif due:
            self.replan('path blocked')

    def on_replan_request(self, msg):
        if self.grid is None:
            return
        points = [(p.position.x, p.position.y) for p in msg.poses]
        if points:
            self.marks = mark(self.marks, self.grid, points)
            self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                                 self.k, self.lam, extra=self.marks,
                                                 lidar=self.lidar)
        self.replan(f'controller stuck, {len(points)} LiDAR points marked')

    def replan(self, why):
        if self.grid is None or self.xy is None or self.goal is None:
            return
        self.cells, points = plan(self.grid, self.blocked, self.cost, self.xy, self.goal,
                                  unknown=self.unknown)
        self.points, self.strikes = points, 0
        msg = Path()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in points or []:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        self.plan_pub.publish(msg)
        if points is None:
            self.get_logger().warn(f'no route to the goal ({why})', throttle_duration_sec=2.0)
        else:
            self.get_logger().info(f'planned {len(points)} points ({why})')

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
