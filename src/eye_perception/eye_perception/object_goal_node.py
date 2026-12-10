"""Drive to an object the operator names: a goal a set distance short of it (see object_goal.py).

    ros2 launch eye_bringup robot.launch.py ... goal_object:=bottle

Subscribes   /eye/objects (String, JSON)        YOLO detections in `world`, from perception_node
             /eye/goal_object (String)          class name to look for; '' stops. A new name or ''
                                                cancels the goal sent for the old one
             /state (Odometry)                  robot position (x, y only)
Publishes    /goal (PoseStamped in `world`)     the drive-to point; frame `cancel` cancels it
             /eye/goal_status (String, JSON)    target, state, message, seen labels, object, goal.
                                                state 'arrived' (with a success message) once the
                                                robot gets within standoff + 4 cm of the object

With the planner and controller running, a search makes the robot drive.

Parameters   goal_object     class to look for at start ('' for none)
             standoff        m between the robot's front and the object's edge at the goal (0.02)
             robot_radius    m from the robot's centre to its front (0.105, TurtleBot3 Burger)
             min_confidence  detections below this are ignored (0.45, the same as perception's yolo_conf)
             stable_count    detections that must agree before the object counts as found (3)
             stable_radius   m; how closely they must agree (0.15)
             window          s; detections older than this are dropped (5.0; YOLO runs once a
                             second, so 3 sightings need more than 2 s)
             move_threshold  m; the object must move this far to send a new goal (0.25)
             seen_window     s; labels detected this recently are listed as seen (5.0)
"""
import json
import math

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from eye_perception.object_goal import GoalPicker


def clean_objects(data):
    """The usable detections in a parsed /eye/objects message, or None if it is malformed."""
    if not isinstance(data, dict) or not isinstance(data.get('objects'), list):
        return None
    try:
        stamp = float(data['stamp'])
    except (KeyError, TypeError, ValueError):
        return None
    objects = []
    for obj in data['objects']:
        try:
            item = {'label': str(obj['label']), 'confidence': float(obj['confidence']),
                    'x': float(obj['x']), 'y': float(obj['y']),
                    'radius': float(obj.get('radius', 0.0))}
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if all(math.isfinite(item[k]) for k in ('confidence', 'x', 'y', 'radius')):
            objects.append(item)
    return stamp, objects


class ObjectGoalNode(Node):

    def __init__(self):
        super().__init__('object_goal_node')
        self.picker = GoalPicker(
            standoff=float(self.declare_parameter('standoff', 0.02).value),
            robot_radius=float(self.declare_parameter('robot_radius', 0.105).value),
            min_confidence=float(self.declare_parameter('min_confidence', 0.45).value),
            stable_count=int(self.declare_parameter('stable_count', 3).value),
            stable_radius=float(self.declare_parameter('stable_radius', 0.15).value),
            window=float(self.declare_parameter('window', 5.0).value),
            move_threshold=float(self.declare_parameter('move_threshold', 0.25).value),
            seen_window=float(self.declare_parameter('seen_window', 5.0).value))
        self.robot_xy = None
        self.last_status = None

        self.goal_pub = self.create_publisher(PoseStamped, '/goal', 10)
        self.status_pub = self.create_publisher(String, '/eye/goal_status', 10)
        self.create_subscription(String, '/eye/objects', self.on_objects, 10)
        self.create_subscription(String, '/eye/goal_object', self.on_target, 10)
        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_timer(0.5, self.publish_status)
        initial = str(self.declare_parameter('goal_object', '').value)
        if initial.strip():
            self.set_target(initial)

    def on_state(self, msg):
        p = msg.pose.pose.position
        if math.isfinite(p.x) and math.isfinite(p.y):
            self.robot_xy = (float(p.x), float(p.y))
            if self.picker.check_arrival(self.robot_xy):
                self.get_logger().info(f'made it to the {self.picker.target}, '
                                       f'{100 * self.picker.done_gap:.0f} cm from it')
                self.publish_status(changed_only=True)

    def on_target(self, msg):
        self.set_target(msg.data)

    def set_target(self, name):
        sent = self.picker.set_target(name)
        if sent:        # the old goal no longer applies: no driving until the new one is found
            self.publish_goal('cancel', 0.0, 0.0)
        if self.picker.target:
            self.get_logger().info(f'looking for {self.picker.target}')
        else:
            self.get_logger().info('stopped looking for an object')
        self.publish_status(changed_only=True)

    def on_objects(self, msg):
        try:
            parsed = clean_objects(json.loads(msg.data))
        except ValueError:
            parsed = None
        if parsed is None:
            self.get_logger().warn('ignoring malformed /eye/objects message',
                                   throttle_duration_sec=10.0)
            return
        stamp, objects = parsed
        goal = self.picker.update(stamp, objects, self.robot_xy)
        if goal is not None:
            self.publish_goal('world', goal[0], goal[1])
            self.get_logger().info(f'goal for {self.picker.target}: ({goal[0]:.2f}, {goal[1]:.2f})')
        self.publish_status(changed_only=True)

    def publish_goal(self, frame, x, y):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)

    def publish_status(self, changed_only=False):
        status = self.picker.status()
        if changed_only and status == self.last_status:
            return
        self.last_status = status
        self.status_pub.publish(String(data=json.dumps(status)))


def main(args=None):
    rclpy.init(args=args)
    try:
        rclpy.spin(ObjectGoalNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
