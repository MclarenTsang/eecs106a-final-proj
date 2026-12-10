"""ROS wrapper around the simulator. Publishes the same topics the real robots do.

    ros2 run eye_sim sim_node --ros-args -p scenario:=replan

Subscribes   /cmd_vel (Twist)           drive command
             /eye/head_cmd (Float64)    head pan, used when eye_mode is 'commanded'
             /clicked_point             RViz "Publish Point": moves the nearest box there
Publishes    /odom, /scan, /eye/robot_fix, /eye/camera_pose, /eye/obstacle_grid
             /eye/seen_objects          the boxes the eye currently maps, by their scenario
                                        names (b1, b2, ...), as perception_node does for tags
             /sim/ground_truth          true pose, for plots and scoring only
             /goal                      the scenario's goal, once, when a planner is listening
             TF odom -> base_footprint -> base_scan
"""
import json
import math

import rclpy
from geometry_msgs.msg import (PointStamped, PoseStamped, PoseWithCovarianceStamped,
                               TransformStamped, Twist)
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from eye_sim.scenarios import SCENARIOS
from eye_sim.simulator import SimConfig, Simulator

WORLD, ODOM, BASE, LASER = 'world', 'odom', 'base_footprint', 'base_scan'


def seen_boxes(boxes, grid, stamp):
    """The boxes the eye's grid marks occupied anywhere under them, as /eye/seen_objects entries."""
    objects = []
    ny, nx = grid.data.shape

    def cell(v, origin):
        return int(math.floor((v - origin) / grid.resolution))

    for i, b in enumerate(boxes):
        x0, x1 = (max(0, min(nx, cell(b.cx + s * b.w / 2, grid.origin[0]) + (s > 0)))
                  for s in (-1, 1))
        y0, y1 = (max(0, min(ny, cell(b.cy + s * b.h / 2, grid.origin[1]) + (s > 0)))
                  for s in (-1, 1))
        if not (b.visible and x1 > x0 and y1 > y0 and (grid.data[y0:y1, x0:x1] == 100).any()):
            continue
        footprint = [[b.cx - b.w / 2, b.cy - b.h / 2], [b.cx + b.w / 2, b.cy - b.h / 2],
                     [b.cx + b.w / 2, b.cy + b.h / 2], [b.cx - b.w / 2, b.cy + b.h / 2]]
        objects.append({'id': 100 + i, 'name': b.name, 'aliases': [f'box {b.name}'],
                        'x': b.cx, 'y': b.cy, 'yaw': 0.0, 'w': b.w, 'h': b.h,
                        'stamp': stamp, 'footprint': footprint})
    return objects
MAX_CATCH_UP = 10              # sim steps per timer tick, if the timer fires late


def yaw_to_quaternion(msg_q, yaw):
    msg_q.z = math.sin(yaw / 2.0)
    msg_q.w = math.cos(yaw / 2.0)


class SimNode(Node):

    def __init__(self):
        super().__init__('sim_node')
        scenario = self.declare_parameter('scenario', 'realistic').value
        seed = self.declare_parameter('seed', 0).value
        eye_mode = self.declare_parameter('eye_mode', 'scenario').value   # or fixed|auto|commanded
        eye_height = self.declare_parameter('eye_height', -1.0).value  # < 0 = scenario default
        self.auto_goal = self.declare_parameter('auto_goal', True).value
        self.wait_for_stack = self.declare_parameter('wait_for_stack', False).value

        spec = dict(SCENARIOS[scenario])
        eye = dict(spec.get('eye', {}))
        if eye_mode != 'scenario':
            eye['mode'] = eye_mode
        if eye_height >= 0.0:
            eye['height'] = eye_height
        spec['eye'] = eye
        self.sim = Simulator(SimConfig.from_dict(spec), seed)
        self.cmd = None

        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        self.fix_pub = self.create_publisher(PoseWithCovarianceStamped, '/eye/robot_fix', 10)
        self.cam_pub = self.create_publisher(PoseStamped, '/eye/camera_pose', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/eye/obstacle_grid', 10)
        self.objects_pub = self.create_publisher(String, '/eye/seen_objects', 10)
        self.truth_pub = self.create_publisher(Odometry, '/sim/ground_truth', 10)
        # A rosbag recorder starting after this one-shot publication can still
        # recover the original goal. RViz can continue publishing volatile goals.
        self.goal_pub = self.create_publisher(PoseStamped, '/goal',
                                              QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._send_laser_tf()

        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(Float64, '/eye/head_cmd', self.on_head_cmd, 10)
        self.create_subscription(PointStamped, '/clicked_point', self.on_click, 10)
        # DDS endpoint discovery can take seconds on a lab laptop. Simulation
        # time begins only once the node can service its first timer callback.
        self.t0 = self.get_clock().now()
        self.create_timer(self.sim.cfg.dt, self.tick)
        self.get_logger().info(f"scenario '{scenario}', seed {seed}, eye mode "
                               f"'{self.sim.cfg.eye.mode}', camera {self.sim.cfg.eye.height} m up")

    def stamp(self, t):
        """Sim time `t` as a ROS time. Sensor stamps are capture times, like on the real robot."""
        return (self.t0 + Duration(seconds=float(t))).to_msg()

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)

    def on_head_cmd(self, msg):
        if self.sim.cfg.eye.mode == 'commanded':
            self.sim.eye.pan_cmd = msg.data

    def on_click(self, msg):
        box = self.sim.world.nearest_box(msg.point.x, msg.point.y)
        if box is not None:
            self.sim.world.move_box(box.name, msg.point.x, msg.point.y)
            self.get_logger().info(f'moved {box.name} to ({msg.point.x:.2f}, {msg.point.y:.2f})')

    def tick(self):
        """Step the simulator up to the wall clock, so it runs in real time even if this
        timer fires late (a loaded laptop, a VM)."""
        # Compare against the same clock that stamps the sensor messages. In
        # a VM, Python's monotonic clock can drift relative to ROS time.
        behind = (self.get_clock().now() - self.t0).nanoseconds * 1e-9 - self.sim.t
        # Under sustained host load the simulated clock can fall permanently
        # behind wall time, making every sensor sample fail the live freshness
        # checks. Pause simulated time instead of emitting an unbounded backlog.
        if behind > 0.2:
            pause = behind - self.sim.cfg.dt
            self.t0 += Duration(seconds=float(pause))
            behind -= pause
        # ROS uses the system clock; on virtualized hosts it can drift relative
        # to the monotonic clock used to schedule simulation steps. Re-anchor
        # simulated capture times when that divergence would make them stale.
        ros_lag = (self.get_clock().now() -
                   (self.t0 + Duration(seconds=float(self.sim.t)))).nanoseconds * 1e-9
        if ros_lag > 0.2:
            self.t0 += Duration(seconds=float(ros_lag - self.sim.cfg.dt))
        elif ros_lag < -0.02:
            self.t0 += Duration(seconds=float(ros_lag))
        for _ in range(min(int(behind / self.sim.cfg.dt) + 1, MAX_CATCH_UP)):
            self.step()

    def step(self):
        out = self.sim.step(self.cmd)
        self.cmd = None
        if out.odom is not None:
            self._publish_odom(out.odom)
            self._publish_truth(out)
            self._publish_camera(out)
        if out.scan is not None:
            self._publish_scan(out.scan)
        for fix in out.fixes:
            self._publish_fix(fix)
        if out.grid is not None:
            self._publish_grid(out.grid)
        if self.auto_goal and self.goal_subscribers_ready():
            self.auto_goal = False
            goal = PoseStamped()
            goal.header.frame_id = WORLD
            goal.header.stamp = self.stamp(out.t)
            goal.pose.position.x, goal.pose.position.y = map(float, self.sim.cfg.goal)
            goal.pose.orientation.w = 1.0
            self.goal_pub.publish(goal)

    def goal_subscribers_ready(self):
        if not self.goal_pub.get_subscription_count():
            return False
        if not self.wait_for_stack:
            return True
        subscribers = {info.node_name for info in self.get_subscriptions_info_by_topic('/goal')}
        return {'planner_node', 'controller_node'} <= subscribers

    def _send_laser_tf(self):
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = BASE, LASER
        tf.transform.translation.z = 0.17
        tf.transform.rotation.w = 1.0
        self.static_tf.sendTransform(tf)

    def _publish_odom(self, odom):
        x, y, th = map(float, odom.pose)
        msg = Odometry()
        msg.header.stamp = self.stamp(odom.stamp)
        msg.header.frame_id, msg.child_frame_id = ODOM, BASE
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        yaw_to_quaternion(msg.pose.pose.orientation, th)
        msg.twist.twist.linear.x = float(odom.v)
        msg.twist.twist.angular.z = float(odom.w)
        self.odom_pub.publish(msg)

        tf = TransformStamped()
        tf.header = msg.header
        tf.child_frame_id = BASE
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation = msg.pose.pose.orientation
        self.tf.sendTransform(tf)

    def _publish_truth(self, out):
        msg = Odometry()
        msg.header.stamp = self.stamp(out.t)
        msg.header.frame_id, msg.child_frame_id = WORLD, 'base_truth'
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(out.truth[0]), float(out.truth[1])
        yaw_to_quaternion(msg.pose.pose.orientation, float(out.truth[2]))
        self.truth_pub.publish(msg)

    def _publish_camera(self, out):
        eye = self.sim.eye
        msg = PoseStamped()
        msg.header.stamp = self.stamp(out.t)
        msg.header.frame_id = WORLD
        msg.pose.position.x, msg.pose.position.y = float(eye.p.x), float(eye.p.y)
        msg.pose.position.z = float(eye.p.height)
        yaw_to_quaternion(msg.pose.orientation, eye.axis)     # x axis = where the camera looks
        self.cam_pub.publish(msg)

    def _publish_scan(self, scan):
        lidar = self.sim.cfg.lidar
        msg = LaserScan()
        msg.header.stamp = self.stamp(scan.stamp)
        msg.header.frame_id = LASER
        msg.angle_min = 0.0
        msg.angle_increment = 2.0 * math.pi / lidar.n_beams
        msg.angle_max = msg.angle_increment * (lidar.n_beams - 1)
        msg.scan_time = 1.0 / lidar.rate
        msg.range_min, msg.range_max = lidar.range_min, lidar.range_max
        msg.ranges = scan.ranges.astype(float).tolist()         # inf = no return
        self.scan_pub.publish(msg)

    def _publish_fix(self, fix):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.stamp(fix.stamp)                # capture time, already in the past
        msg.header.frame_id = WORLD
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(fix.pose[0]), float(fix.pose[1])
        yaw_to_quaternion(msg.pose.pose.orientation, float(fix.pose[2]))
        cov = [0.0] * 36
        for i, a in enumerate((0, 1, 5)):                       # x, y, yaw rows of the 6x6
            for j, b in enumerate((0, 1, 5)):
                cov[6 * a + b] = float(fix.cov[i, j])
        msg.pose.covariance = cov
        self.fix_pub.publish(msg)

    def _publish_grid(self, grid):
        msg = OccupancyGrid()
        msg.header.stamp = self.stamp(grid.stamp)
        msg.header.frame_id = WORLD
        msg.info.resolution = float(grid.resolution)
        msg.info.height, msg.info.width = grid.data.shape
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, grid.origin)
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.data.astype('int8').ravel().tolist()    # row-major, row 0 at the origin
        self.grid_pub.publish(msg)
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.objects_pub.publish(String(data=json.dumps(seen_boxes(self.sim.world.boxes.values(),
                                                                   grid, stamp))))


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(SimNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
