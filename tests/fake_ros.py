"""Just enough of rclpy and the message packages to run our nodes' callbacks without ROS.

    def test_something(monkeypatch):
        mod = fake_ros.load('eye_control.controller_node', monkeypatch, params={'v_max': 0.1})
        node = mod.ControllerNode()
        node.subs['/state'](fake_ros.odometry(1.0, 2.0, 0.0))
        node.timers[0]()                       # one tick of the control loop
        node.pubs['/cmd_vel'].last.linear.x

`load` puts fake modules in sys.modules (undone by monkeypatch after the test)
and imports the node module fresh. A fake Node records every publisher,
subscription and timer by topic, so a test calls callbacks directly and reads
what was published. This checks our wiring and logic, not ROS itself: run the
launch file on a ROS machine for that.
"""
import importlib
import math
import sys
import types


class Msg:
    """A message: plain attributes, set from keywords."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __repr__(self):
        return f'Msg({self.__dict__})'


def _vector():
    return Msg(x=0.0, y=0.0, z=0.0)


def _quaternion():
    return Msg(x=0.0, y=0.0, z=0.0, w=1.0)


def _header():
    return Msg(stamp=Msg(sec=0, nanosec=0), frame_id='')


class Vector3Stamped(Msg):
    def __init__(self):
        super().__init__(header=_header(), vector=_vector())


class Pose(Msg):
    def __init__(self):
        super().__init__(position=_vector(), orientation=_quaternion())


class PoseStamped(Msg):
    def __init__(self):
        super().__init__(header=_header(), pose=Pose())


class Point32(Msg):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        super().__init__(x=x, y=y, z=z)


class PolygonStamped(Msg):
    def __init__(self):
        super().__init__(header=_header(), polygon=Msg(points=[]))


class PoseArray(Msg):
    def __init__(self):
        super().__init__(header=_header(), poses=[])


class TransformStamped(Msg):
    def __init__(self):
        super().__init__(header=_header(), child_frame_id='',
                         transform=Msg(translation=_vector(), rotation=_quaternion()))


class TransformBroadcaster:
    def __init__(self, node):
        self.sent = []

    def sendTransform(self, transform):
        self.sent.append(transform)


class Twist(Msg):
    def __init__(self):
        super().__init__(linear=_vector(), angular=_vector())


class Path(Msg):
    def __init__(self):
        super().__init__(header=_header(), poses=[])


class Odometry(Msg):
    def __init__(self):
        super().__init__(header=_header(), child_frame_id='',
                         pose=Msg(pose=Pose(), covariance=[0.0] * 36),
                         twist=Msg(twist=Twist(), covariance=[0.0] * 36))


class LaserScan(Msg):
    def __init__(self):
        super().__init__(header=_header(), angle_min=0.0, angle_max=0.0, angle_increment=0.0,
                         scan_time=0.0, range_min=0.0, range_max=0.0, ranges=[])


class TimeReference(Msg):
    def __init__(self):
        super().__init__(header=_header(), time_ref=Msg(sec=0, nanosec=0), source='')


class OccupancyGrid(Msg):
    def __init__(self):
        super().__init__(header=_header(),
                         info=Msg(resolution=0.0, width=0, height=0, origin=Pose()), data=[])


class PoseWithCovarianceStamped(Msg):
    def __init__(self):
        super().__init__(header=_header(), pose=Msg(pose=Pose(), covariance=[0.0] * 36))


class Image(Msg):
    """`data` holds the numpy image itself; the fake CvBridge hands it straight back."""

    def __init__(self):
        super().__init__(header=_header(), height=0, width=0, encoding='bgr8', data=None)


class CameraInfo(Msg):
    def __init__(self):
        super().__init__(header=_header(), height=0, width=0, distortion_model='plumb_bob',
                         d=[], k=[0.0] * 9)


class Float64(Msg):
    def __init__(self, data=0.0):
        super().__init__(data=data)


class String(Msg):
    def __init__(self, data=''):
        super().__init__(data=data)


class CvBridge:
    def imgmsg_to_cv2(self, msg, desired_encoding='passthrough'):
        return msg.data

    def cv2_to_imgmsg(self, array, encoding):
        msg = Image()
        msg.height, msg.width = array.shape[:2]
        msg.data, msg.encoding = array, encoding
        return msg


class Publisher:
    def __init__(self, topic):
        self.topic = topic
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)

    @property
    def last(self):
        return self.sent[-1] if self.sent else None

    def get_subscription_count(self):
        return 1


class Logger:
    def __init__(self):
        self.lines = []

    def _log(self, level):
        return lambda text, **_: self.lines.append((level, text))

    def __getattr__(self, level):
        if level in ('debug', 'info', 'warn', 'warning', 'error', 'fatal'):
            return self._log(level)
        raise AttributeError(level)


class Node:
    """Records what the node creates. `params` overrides declare_parameter defaults."""

    params = {}

    def __init__(self, name):
        self.name = name
        self.pubs = {}
        self.subs = {}
        self.timers = []
        self.logger = Logger()

    def declare_parameter(self, name, default):
        return Msg(value=self.params.get(name, default))

    def create_publisher(self, msg_type, topic, qos):
        self.pubs[topic] = Publisher(topic)
        return self.pubs[topic]

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subs[topic] = callback

    def create_timer(self, period, callback, clock=None):
        self.timers.append(callback)

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return Msg(now=lambda: Msg(to_msg=lambda: Msg(sec=0, nanosec=0)))


def _modules(params):
    node_cls = type('Node', (Node,), {'params': dict(params)})
    rclpy = types.ModuleType('rclpy')
    rclpy.init = lambda **kw: None
    rclpy.spin = lambda node: None
    rclpy.shutdown = lambda: None
    mods = {
        'rclpy': rclpy,
        'rclpy.clock': Msg(Clock=Msg, ClockType=Msg(STEADY_TIME='steady')),
        'builtin_interfaces.msg': Msg(Time=Msg),
        'rclpy.node': Msg(Node=node_cls),
        'rclpy.qos': Msg(qos_profile_sensor_data='sensor_data'),
        'rclpy.signals': Msg(SignalHandlerOptions=Msg(NO='no')),
        'rclpy.executors': Msg(ExternalShutdownException=type('ExternalShutdown', (Exception,), {})),
        'geometry_msgs': types.ModuleType('geometry_msgs'),
        'geometry_msgs.msg': Msg(Point32=Point32, PolygonStamped=PolygonStamped,
                                 Pose=Pose, PoseArray=PoseArray, PoseStamped=PoseStamped,
                                 PoseWithCovarianceStamped=PoseWithCovarianceStamped, Twist=Twist,
                                 TransformStamped=TransformStamped, Vector3Stamped=Vector3Stamped),
        'nav_msgs': types.ModuleType('nav_msgs'),
        'nav_msgs.msg': Msg(Odometry=Odometry, Path=Path, OccupancyGrid=OccupancyGrid),
        'std_msgs': types.ModuleType('std_msgs'),
        'std_msgs.msg': Msg(Float64=Float64, String=String),
        'sensor_msgs': types.ModuleType('sensor_msgs'),
        'sensor_msgs.msg': Msg(LaserScan=LaserScan, Image=Image, CameraInfo=CameraInfo,
                               TimeReference=TimeReference),
        'tf2_ros': Msg(TransformBroadcaster=TransformBroadcaster),
        'cv_bridge': Msg(CvBridge=CvBridge, CvBridgeError=type('CvBridgeError', (Exception,), {})),
    }
    return mods


def load(module_name, monkeypatch, params=None):
    """Import `module_name` against fake ROS modules. Returns the fresh module."""
    for name, mod in _modules(params or {}).items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    mod = importlib.import_module(module_name)
    monkeypatch.delitem(sys.modules, module_name)       # next load imports it again
    return mod


# --- message builders -------------------------------------------------------------------------

def odometry(x, y, yaw):
    msg = Odometry()
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
    msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
    return msg


def path(points):
    msg = Path()
    for x, y in points:
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y = x, y
        msg.poses.append(pose)
    return msg


def scan(ranges, angle_min=0.0, angle_increment=None, range_min=0.12, range_max=3.5):
    msg = LaserScan()
    msg.ranges = list(ranges)
    msg.angle_min = angle_min
    msg.angle_increment = angle_increment or 2 * math.pi / len(msg.ranges)
    msg.range_min, msg.range_max = range_min, range_max
    return msg


def grid(data, resolution, origin=(0.0, 0.0), frame='world'):
    msg = OccupancyGrid()
    msg.header.frame_id = frame
    msg.info.height, msg.info.width = data.shape
    msg.info.resolution = resolution
    msg.info.origin.position.x, msg.info.origin.position.y = origin
    msg.data = data.astype('int8').ravel().tolist()
    return msg


def goal(x, y):
    msg = PoseStamped()
    msg.pose.position.x, msg.pose.position.y = x, y
    return msg


def image(array, stamp=0.0, encoding='bgr8'):
    msg = Image()
    msg.header.stamp.sec = int(stamp)
    msg.header.stamp.nanosec = int(round((stamp - int(stamp)) * 1e9))
    msg.height, msg.width = array.shape[:2]
    msg.encoding = encoding
    msg.data = array
    return msg


def camera_info(K, d=(), width=1280, height=720):
    msg = CameraInfo()
    msg.k = [float(v) for v in list(K.ravel())]
    msg.d = [float(v) for v in d]
    msg.width, msg.height = width, height
    return msg


def stamped(msg, seconds):
    """Set a message's header stamp, in seconds. Returns the message."""
    msg.header.stamp.sec = int(seconds)
    msg.header.stamp.nanosec = int(round((seconds - int(seconds)) * 1e9))
    return msg


def polygon(points, frame='world'):
    msg = PolygonStamped()
    msg.header.frame_id = frame
    msg.polygon.points = [Point32(x, y) for x, y in points]
    return msg


def pose_array(points):
    msg = PoseArray()
    for x, y in points:
        pose = Pose()
        pose.position.x, pose.position.y = x, y
        msg.poses.append(pose)
    return msg
