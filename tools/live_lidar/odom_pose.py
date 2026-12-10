"""Stand-in pose and empty obstacle grid so planner_node maps live /scan with no camera.

With odometry: /odom is republished as /state in `world` (world = the robot's odom frame).
With no odometry for WAIT seconds (the wheel driver is down): the robot is taken to be standing
still at the origin, and /state is stamped from each scan.
An empty obstacle grid SIZE metres square is centred on where the robot started.
Publishes nothing that moves a robot.
"""
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster

SIZE, RES, WAIT = 6.0, 0.025, 4.0


class OdomPose(Node):
    def __init__(self):
        super().__init__('odom_pose')
        self.origin = None
        self.mode = None            # 'odom' or 'still'
        self.first_scan = None
        self.state_pub = self.create_publisher(Odometry, '/state', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/eye/obstacle_grid', 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.static_tf = StaticTransformBroadcaster(self)
        self.frames = [self.identity('world', 'odom')]
        self.static_tf.sendTransform(self.frames)
        self.create_timer(0.5, self.publish_grid)

    def identity(self, parent, child):
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = parent, child
        tf.transform.rotation.w = 1.0
        return tf

    def on_odom(self, msg):
        if self.mode == 'still':
            self.get_logger().warn('odometry is back: restart this helper to follow it',
                                   throttle_duration_sec=10.0)
            return
        if self.mode is None:
            p = msg.pose.pose.position
            self.mode, self.origin = 'odom', (p.x - SIZE / 2.0, p.y - SIZE / 2.0)
            self.get_logger().info(f'following odometry from ({p.x:.2f}, {p.y:.2f})')
        msg.header.frame_id = 'world'
        self.state_pub.publish(msg)

    def on_scan(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.first_scan is None:
            self.first_scan = now
        if self.mode is None and now - self.first_scan > WAIT:
            self.mode, self.origin = 'still', (-SIZE / 2.0, -SIZE / 2.0)
            self.frames.append(self.identity('odom', 'base_footprint'))
            self.static_tf.sendTransform(self.frames)
            self.get_logger().warn('no odometry: taking the robot as standing still at the origin')
        if self.mode == 'still':
            state = Odometry()
            state.header.stamp, state.header.frame_id = msg.header.stamp, 'world'
            state.child_frame_id = 'base_footprint'
            state.pose.pose.orientation.w = 1.0
            self.state_pub.publish(state)

    def publish_grid(self):
        if self.origin is None:
            return
        n = int(round(SIZE / RES))
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.info.resolution = RES
        msg.info.width = msg.info.height = n
        msg.info.origin.position.x, msg.info.origin.position.y = self.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = [0] * (n * n)
        self.grid_pub.publish(msg)


rclpy.init()
rclpy.spin(OdomPose())
