"""Draw the field map (LiDAR map + what Reachy sees + the robot + what YOLO detected) twice a second.

Subscribes   /state (Odometry)                         EKF pose: odometry corrected by camera fixes
             /odom (Odometry)                          raw odometry: the "odometry only" trail
             /scan (LaserScan)                         mapped at the /state pose at the scan's stamp
             /eye/obstacle_grid (OccupancyGrid)        what Reachy's camera sees
             /eye/robot_fix (PoseWithCovarianceStamped)  the camera's fixes of the robot
             /eye/camera_pose (PoseStamped)            where the camera is and which way it looks
             /plan (Path), /goal (PoseStamped)         the route and its end
             /sim/ground_truth (Odometry)              simulator only
             /eye/objects (String, JSON)               the objects YOLO detected, in world coordinates
             /eye/goal_status (String, JSON)           what the goal-object driver is doing: shown on
                                                       the page for 3 s after each message
             /image_raw (Image)                        the camera picture, bgr8 or rgb8; only with
                                                       show_camera:=true or port > 0 (frames are
                                                       decoded at most every 0.15 s)
             /eye/reset (Empty)                        start a clean run: forget the map, the
                                                       trails, the fixes, the objects, and restart
                                                       the clock. ekf_node forgets its pose too
Publishes    /eye/reset (Empty), once per press of the page's Reset button (only with port > 0).
             With drive:=true also /eye/goal_object (String), the object the page's Drive button
             was pressed for ('' for Stop), once per press. That moves the robot.
             With drive enabled, /navigate can also issue a standard /goal to the saved start
             or to the stopping point for a selected object, after the label driver is idle.
             Searching (the page's Locate button) only highlights an object and publishes nothing.
             It writes `output_dir`/map.png and an index.html that reloads it.

Open `output_dir`/index.html in a browser. On a base station with no display the repo is
bind-mounted into the container, so the folder is also on the host: open the file there.
With port > 0 it also serves a page (the map, a search bar, Reachy's camera, the detected objects)
at http://host:port/. Unless drive is true the page can only change which object is highlighted.

The picture is eye_bringup/field_map.py (tools/draw_field_map.py draws the same one from a
recording). /goal is subscribed like the planner does, so a goal published before this node
started is not seen.

Parameters   arena_width, arena_height, grid_resolution   as perception_node
             margin           m of room around the arena that the LiDAR map covers (1.5: the
                              camera stands up to 1.4 m outside the arena edge)
             show_camera      subscribe to /image_raw and show a thumbnail (default false)
             port             serve the web page on this port (default 0: no web page)
             host             address it listens on (127.0.0.1; 0.0.0.0 inside a Docker container)
             drive            show the page's Drive button, which publishes /eye/goal_object (false)
             laser_x, laser_y, laser_yaw   laser in the base, as ekf_node
             view_width_deg, robot_radius, tags_file (anchor tags to mark), output_dir, period
"""
import json
import math
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rcl_interfaces.msg import Log
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Image, LaserScan
from std_msgs.msg import Empty, String

from eye_bringup.field_map import VIEWER_HTML, FieldMap, encode_png, parse_objects, write
from eye_bringup.field_map_web import MapServer
from eye_bringup.selected_goal import SelectedGoal

IMAGE_WIDTH = 320                  # px, the camera picture is kept this wide
IMAGE_PERIOD = 0.15                # s between camera pictures that are decoded
GOAL_STATUS_STALE = 3.0            # s after which the page stops showing /eye/goal_status
LOOPBACK_HOSTS = ('127.0.0.1', 'localhost', '::1')


def seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_of(msg):
    p = msg.pose.pose if hasattr(msg.pose, 'pose') else msg.pose
    return p.position.x, p.position.y, yaw_of(p.orientation)


def decode_image(msg):
    """A small BGR picture from a bgr8 or rgb8 Image message, else None."""
    if msg.encoding not in ('bgr8', 'rgb8') or not msg.width or not msg.height:
        return None
    raw = msg.data
    data = np.frombuffer(raw, np.uint8) if isinstance(raw, (bytes, bytearray)) \
        else np.asarray(raw, dtype=np.uint8)
    data = data.reshape(-1)
    step = getattr(msg, 'step', 0) or msg.width * 3
    if step < msg.width * 3 or data.size < msg.height * step:     # a short or malformed message
        return None
    photo = data[:msg.height * step].reshape(msg.height, step)[:, :msg.width * 3]
    photo = photo.reshape(msg.height, msg.width, 3)
    if msg.encoding == 'rgb8':
        photo = photo[:, :, ::-1]
    size = (IMAGE_WIDTH, max(1, msg.height * IMAGE_WIDTH // msg.width))
    return cv2.resize(np.ascontiguousarray(photo), size, interpolation=cv2.INTER_AREA)


class FieldMapNode(Node):

    def __init__(self):
        super().__init__('field_map_node')
        param = self.param
        tags_file = param('tags_file', '')
        self.map = FieldMap(
            arena=(param('arena_width', 2.0), param('arena_height', 1.5)),
            resolution=param('grid_resolution', 0.025), margin=param('margin', 1.5),
            laser=tuple(param(f'laser_{axis}', 0.0) for axis in ('x', 'y', 'yaw')),
            view_width_deg=param('view_width_deg', 75.0), robot_radius=param('robot_radius', 0.105),
            anchors=self.load_anchors(tags_file) if tags_file else ())
        self.output_dir = param('output_dir', 'field_map')
        self.show_camera = param('show_camera', False)
        self.t0 = time.monotonic()
        self.last_image = -math.inf
        self.pending = None                # a search text from the web page, until tick takes it
        self.drive_pending = False         # likewise for Drive: '' is a value (stop), so a flag
        self.drive_label = ''
        self.reset_pending = False         # likewise for Reset
        self.fix_paused = False
        self.last_replan = None
        self.pose_at = self.home = self.selected_goal = None
        self.battery = None                      # (volts, when) from the TurtleBot's /battery_state
        self.goal_status = None            # (time, dict) of the last /eye/goal_status
        self.lock = threading.Lock()       # on_select runs on the HTTP thread
        self.server = None
        self.camera_shown = False          # the server holds a camera picture

        os.makedirs(self.output_dir, exist_ok=True)
        page = os.path.join(self.output_dir, 'index.html')
        try:
            with open(page, 'w', encoding='utf-8') as f:
                f.write(VIEWER_HTML)
            self.get_logger().info(f'field map: open {os.path.abspath(page)} in a browser')
        except OSError as exc:
            self.get_logger().warn(f'cannot write {page}: {exc}')

        self.create_subscription(Odometry, '/state', self.on_state, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(BatteryState, '/battery_state', self.on_battery, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, '/eye/obstacle_grid', self.on_grid, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/eye/robot_fix', self.on_fix, 10)
        self.create_subscription(PoseStamped, '/eye/camera_pose', self.on_camera, 10)
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.create_subscription(PoseStamped, '/goal', self.on_goal, 10)
        self.create_subscription(Odometry, '/sim/ground_truth', self.on_truth, 10)
        self.create_subscription(String, '/eye/objects', self.on_objects, 10)
        self.create_subscription(String, '/eye/goal_status', self.on_goal_status, 10)
        self.create_subscription(Empty, '/eye/reset', self.on_reset_msg, 10)
        self.reset_pub = None              # made with the web page, the only thing that resets
        self.drive = param('drive', False)
        self.drive_pub = self.create_publisher(String, '/eye/goal_object', 10) if self.drive else None
        self.point_pub = self.create_publisher(PoseStamped, '/goal', 10) if self.drive else None
        self.start_server(param('host', '127.0.0.1'), param('port', 0))
        if self.show_camera or self.server is not None:
            self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_timer(param('period', 0.5), self.tick)

    def param(self, name, default):
        return self.declare_parameter(name, default).value

    def start_server(self, host, port):
        if port <= 0:
            return
        server = MapServer(host, port, on_select=self.on_select,
                           on_drive=self.on_drive if self.drive else None, on_reset=self.on_reset,
                           on_navigate=self.on_navigate if self.drive else None)
        try:
            server.start()
        except OSError as exc:          # the picture file still works without the page
            self.get_logger().error(f'field map: cannot serve the web page on port {port}: {exc}')
            return
        self.server = server
        # Volatile subscription: never replay a pause or reroute from an earlier run.
        self.create_subscription(Log, '/rosout', self.on_navigation_log, 10)
        self.reset_pub = self.create_publisher(Empty, '/eye/reset', 10)
        if self.drive and host not in LOOPBACK_HOSTS:
            self.get_logger().warning(
                f'field map: the page on {host}:{port} can drive the robot (drive:=true) and anyone '
                'who can reach this port can press Drive. Publish the port only to 127.0.0.1 '
                '(docker -p 127.0.0.1:PORT:PORT), never to the network.')
        shown = '127.0.0.1' if host == '0.0.0.0' else host
        self.get_logger().info(f'field map: open http://{shown}:{port}/')

    def close(self):
        if self.server is not None:
            self.server.stop()

    @staticmethod
    def load_anchors(path):
        """[(id, x, y)] of the anchor tags in tags.yaml, the file perception_node loads."""
        from eye_perception.tag_pipeline import load_tags

        anchors = load_tags(path)[2]
        return [(tag_id, float(T[0, 3]), float(T[1, 3])) for tag_id, T in anchors.items()]

    def now(self):
        """Seconds since this node started: only ever compared with itself."""
        return time.monotonic() - self.t0

    def on_state(self, msg):
        previous = self.map.pose
        self.map.on_state(seconds(msg.header.stamp), pose_of(msg))
        if self.map.pose is not previous:
            self.pose_at = self.now()
            if self.home is None:
                self.home = self.map.pose[:2]
            self.advance_goal()

    def on_navigation_log(self, msg):
        """Listen only for explicit markers. Never infer obstacles from an ordinary plan update."""
        name = msg.name.rsplit('.', 1)[-1]
        if name == 'controller_node' and msg.msg in ('eve:fix_pause', 'eve:fix_clear'):
            self.fix_paused = msg.msg == 'eve:fix_pause'
        elif name == 'planner_node' and msg.msg == 'eve:obstacle_replan':
            self.last_replan = self.now()

    def on_odom(self, msg):
        self.map.on_odom(pose_of(msg))

    def on_battery(self, msg):
        volts = float(msg.voltage)
        if math.isfinite(volts) and volts > 0:
            self.battery = volts, self.now()

    def on_scan(self, msg):
        self.map.on_scan(seconds(msg.header.stamp), np.asarray(msg.ranges, dtype=float),
                         msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)

    def on_grid(self, msg):
        width, height = msg.info.width, msg.info.height
        if len(msg.data) != width * height:             # a malformed grid must not end the node
            self.get_logger().warning(
                f"field map: ignoring Reachy's grid, it has {len(msg.data)} cells but "
                f'{width}x{height} were announced', throttle_duration_sec=5.0)
            return
        data = np.asarray(msg.data, dtype=np.int8).reshape(height, width)
        origin = (msg.info.origin.position.x, msg.info.origin.position.y)
        if not self.map.on_grid(data, msg.info.resolution, origin):
            self.get_logger().warning(
                f"field map: Reachy's grid ({msg.info.resolution:g} m cells, origin "
                f'{origin[0]:.3f} {origin[1]:.3f}, {msg.info.width}x{msg.info.height}) does not fit '
                f'the map ({self.map.res:g} m cells, arena {self.map.arena[0]:g} x '
                f'{self.map.arena[1]:g} m); it needs the same resolution, an origin on a cell corner '
                'and an overlap with the arena, so the Reachy layer is missing. Check arena_width, '
                'arena_height and grid_resolution.', throttle_duration_sec=5.0)

    def on_fix(self, msg):
        self.map.on_fix(self.now(), pose_of(msg))

    def on_camera(self, msg):
        p = msg.pose.position
        self.map.on_camera(self.now(), p.x, p.y, yaw_of(msg.pose.orientation))   # body x: the view

    def on_plan(self, msg):
        self.map.on_plan([(p.pose.position.x, p.pose.position.y) for p in msg.poses])

    def on_goal(self, msg):
        xy = (msg.pose.position.x, msg.pose.position.y)
        self.last_replan = None
        self.map.on_goal(xy if msg.header.frame_id in ('', 'world') else None)

    def on_truth(self, msg):
        self.map.on_truth(pose_of(msg))

    def on_objects(self, msg):
        objects = parse_objects(msg.data)
        self.map.on_objects(self.now(), objects)
        self.advance_goal(objects)

    def on_navigate(self, label, near):
        self.on_drive((label, near))

    def publish_point(self, xy):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world' if xy is not None else 'cancel'
        if xy is not None:
            msg.pose.position.x, msg.pose.position.y = map(float, xy)
        msg.pose.orientation.w = 1.0
        self.point_pub.publish(msg)

    def clear_selection(self):
        if self.selected_goal is not None and self.selected_goal.xy is not None:
            self.publish_point(None)
        self.selected_goal = None

    def advance_goal(self, objects=None):
        if self.selected_goal is None:
            return
        with self.lock:
            if self.drive_pending or self.reset_pending:
                return
        now = self.now()
        robot = self.map.pose[:2] if self.pose_at is not None and now - self.pose_at <= 2. else None
        self.selected_goal.advance(now, robot, self.home, objects, self.publish_point)

    def on_select(self, label):
        """The web page's search text. HTTP thread: store it, tick does the rest."""
        with self.lock:
            self.pending = label

    def on_drive(self, label):
        """Drive was pressed (HTTP thread, only exists with drive:=true): tick publishes it."""
        with self.lock:
            self.drive_label, self.drive_pending = label, True

    def on_reset(self):
        """Reset was pressed (HTTP thread): tick publishes /eye/reset, and on_reset_msg clears."""
        with self.lock:
            self.reset_pending = True

    def on_reset_msg(self, msg):
        """/eye/reset, from the page or anyone else: a clean run, clock back to zero."""
        self.clear_selection()
        self.home = None
        with self.lock:
            self.drive_pending = False
        self.map.reset()
        self.fix_paused = False
        self.last_replan = self.pose_at = None
        self.t0 = time.monotonic()
        self.last_image = -math.inf
        self.goal_status = None
        if self.server is not None and self.camera_shown:
            self.server.set_camera(None)
        self.camera_shown = False
        self.get_logger().info('field map: reset for a clean run')

    def on_goal_status(self, msg):
        try:
            status = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(status, dict):
            self.goal_status = (self.now(), status)
            if self.selected_goal is not None:
                if status.get('state') == 'idle' and not status.get('target'):
                    self.selected_goal.ready = True
                    self.advance_goal()
                elif self.selected_goal.ready and status.get('target'):
                    # A new external named request supersedes this selection.
                    self.clear_selection()

    def on_image(self, msg):
        now = self.now()
        if now - self.last_image < IMAGE_PERIOD:
            return
        photo = decode_image(msg)
        if photo is not None:
            self.last_image = now
            self.map.on_image(now, photo)
            if self.server is not None:
                jpeg = self.map.camera_jpeg(now)
                self.server.set_camera(jpeg)
                self.camera_shown = jpeg is not None

    def apply_requests(self):
        with self.lock:
            label, self.pending = self.pending, None
            drive = self.drive_label if self.drive_pending else None
            self.drive_pending = False
            reset, self.reset_pending = self.reset_pending, False
        if label is not None:
            self.map.select(label)
        if drive is not None and self.drive_pub is not None:
            self.clear_selection()
            if isinstance(drive, tuple):
                name, near = drive
                if not reset:
                    self.selected_goal = SelectedGoal(name, near, self.now(), self.map.robot_radius)
                drive = ''
            self.drive_pub.publish(String(data=drive))
        if reset:
            self.clear_selection()
        self.advance_goal()
        if reset and self.reset_pub is not None:
            self.reset_pub.publish(Empty())

    def state(self, now):
        state = self.map.state(now)
        state['drive'] = bool(self.drive)
        state['home'] = self.home
        state['fix_paused'] = self.fix_paused
        state['replan_at'] = self.last_replan
        state['pose_age'] = None if self.pose_at is None else max(0., now - self.pose_at)
        # WALL-E's battery, for Eve's low-battery warning. None if nothing came in the last 30 s.
        state['battery'] = (None if self.battery is None or now - self.battery[1] > 30.0 else
                            {'volts': round(self.battery[0], 2), 'age': round(now - self.battery[1], 1)})
        if self.pose_at is None or now - self.pose_at > 2.0:
            state['remaining_m'] = None
        last = self.goal_status
        state['goal_status'] = last[1] if last and now - last[0] <= GOAL_STATUS_STALE else None
        if self.selected_goal is not None:
            state['goal_status'] = self.selected_goal.status()
        return state

    def tick(self):
        now = self.now()
        try:
            self.apply_requests()
            image = self.map.render(now, thumbnail=self.show_camera)
            written = write(image, os.path.join(self.output_dir, 'map.png'))
            if self.server is not None:
                self.server.set_map(encode_png(image), self.state(now))
                if self.camera_shown and not self.map.camera_fresh(now):
                    self.server.set_camera(None)            # the picture went stale
                    self.camera_shown = False
        except Exception as exc:        # a bad value in one picture must not end the node
            self.get_logger().warning(f'field map: could not draw the picture: {exc!r}',
                                      throttle_duration_sec=5.0)
            return
        if not written:
            self.get_logger().warn('cannot write map.png (open elsewhere?), will retry',
                                   throttle_duration_sec=10.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FieldMapNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
