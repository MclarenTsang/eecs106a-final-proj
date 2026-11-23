"""ROS wrapper around the costmap and A*.

Subscribes   /eye/obstacle_grid (OccupancyGrid in `world`)   what the eye sees
             /state (Odometry)                               where the robot is
             /goal (PoseStamped)                             RViz "2D Goal Pose", remapped to /goal
             /replan_request (PoseArray in `world`)          from the controller after it got
                                                             stuck: mark these points blocked
                                                             for the rest of the run, replan
Publishes    /plan (Path)        a new path whenever the goal changes or the old path is blocked.
                                 An empty path means "no route": the controller stops.
             /costmap            what the planner is planning on, for RViz
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from eye_planning.astar import path_blocked, plan
from eye_planning.costmap import UNKNOWN, Grid, build_cost, mark, remember


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')
        self.robot_radius = self.declare_parameter('robot_radius', 0.105).value
        self.margin = self.declare_parameter('margin', 0.075).value
        self.memory = self.grid = self.blocked = self.cost = self.marks = None
        self.xy = self.goal = self.cells = None
        self.frame = 'world'

        self.plan_pub = self.create_publisher(Path, '/plan', 10)
        self.costmap_pub = self.create_publisher(OccupancyGrid, '/costmap', 10)
        self.create_subscription(OccupancyGrid, '/eye/obstacle_grid', self.on_grid, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(PoseStamped, '/goal', self.on_goal, 10)
        self.create_subscription(PoseArray, '/replan_request', self.on_replan_request, 10)

    def on_state(self, msg):
        first = self.xy is None
        self.xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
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
        self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                             extra=self.marks)
        self.publish_costmap(msg)
        if self.cells is None or path_blocked(self.cells, self.blocked):
            self.replan('path blocked' if self.cells else 'no path yet')

    def on_replan_request(self, msg):
        if self.grid is None:
            return
        points = [(p.position.x, p.position.y) for p in msg.poses]
        if points:
            self.marks = mark(self.marks, self.grid, points)
            self.blocked, self.cost = build_cost(self.grid, self.robot_radius, self.margin,
                                                 extra=self.marks)
        self.replan(f'controller stuck, {len(points)} LiDAR points marked')

    def replan(self, why):
        if self.grid is None or self.xy is None or self.goal is None:
            return
        self.cells, points = plan(self.grid, self.blocked, self.cost, self.xy, self.goal)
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

    def publish_costmap(self, source):
        out = np.clip((self.cost - 1.0) * 20.0, 0, 99).astype(np.int8)
        out[self.grid.data == UNKNOWN] = -1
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
