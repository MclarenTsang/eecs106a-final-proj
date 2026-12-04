"""Stand-in /odom for testing Reachy's head tracking while the TurtleBot has no ROS.

    python3 tools/fake_odom.py          # in a sourced ROS 2 terminal, with robot.launch.py running

The EKF only publishes /state when /odom comes in, and the head tracker follows /state,
so with no TurtleBot driver the head just sweeps past the robot's tag. This publishes
/odom at 30 Hz so the chain runs: tag seen -> /eye/robot_fix -> EKF /state -> head follows.

The pose it publishes copies the latest /eye/robot_fix. Odometry that says "standing still"
doesn't work: the EKF's uncertainty only grows with distance driven, so when you carry the
robot its fixes get gated out as outliers and the EKF resets about once a second.

Only for bench tests, robot carried by hand. An anchor tag (10-13) must be in view or there
are no fixes. Stops itself if anything else publishes /odom (e.g. the real TurtleBot driver).
"""
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class FakeOdom(Node):

    def __init__(self):
        super().__init__('fake_odom')
        self.pub = self.create_publisher(Odometry, '/odom', qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/eye/robot_fix', self.on_fix, 10)
        self.pose = None
        self.fixes = 0
        self.create_timer(1 / 30, self.tick)
        self.create_timer(5.0, self.report)
        self.get_logger().info('waiting for the first /eye/robot_fix (needs an anchor in view)')

    def on_fix(self, msg):
        self.pose = msg.pose.pose
        self.fixes += 1

    def tick(self):
        if self.count_publishers('/odom') > 1:
            self.get_logger().error('something else publishes /odom (real driver?). Stopping.')
            raise SystemExit(1)
        if self.pose is None:
            return  # start at the first fix: a jump from (0, 0) would look like driving there
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_footprint'
        msg.pose.pose = self.pose
        self.pub.publish(msg)

    def report(self):
        self.get_logger().info(f'{self.fixes / 5:.1f} robot fixes/s in the last 5 s')
        self.fixes = 0


def main():
    rclpy.init()
    try:
        rclpy.spin(FakeOdom())
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
