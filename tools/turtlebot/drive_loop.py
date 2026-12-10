#!/usr/bin/env python3
"""Drive a loop around the detected objects (bottles by default): waypoints on a circle, sent one
after another on /goal while robot.launch.py runs with the planner and controller. With
--shape figure8 and two objects it goes round one, through the gap, and round the other the
other way.

Run it in a ROS shell on the base station (ROS_DOMAIN_ID=106), with someone at the robot:

    python3 -u tools/turtlebot/drive_loop.py --dry --margin 0.2   # show the loop, send nothing
    python3 -u tools/turtlebot/drive_loop.py --margin 0.2         # drive it; --laps 2 for two
    python3 -u tools/turtlebot/drive_loop.py --shape figure8 --margin 0.12 --dry

A figure 8 needs a gap of about 36 cm between the two objects (robot plus keep-out) and room for
a loop round each inside the map: launch with a bigger arena_width/arena_height if the floor
past the map edge is clear, and fix_timeout:=12 so a bottle hiding the robot from Reachy for a
few seconds doesn't stop it.

It averages a few seconds of /eye/objects (YOLO, so launch with yolo_model:=...), puts --points
waypoints on a circle around all of them (bottle edge + --margin + robot radius), slides blocked
waypoints in or out until the costmap is free, and draws the loop on /eye/loop (nav_msgs/Path)
for RViz. A waypoint counts as reached within 15 cm; if the robot sits still 8 s short of one,
it is sent again. Ctrl-C stops sending; the robot stops at the waypoint it is heading for.
Run it with `docker exec -it` (not plain `docker exec`), or Ctrl-C leaves it running.
"""
import argparse, json, math, sys, time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from std_msgs.msg import String
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

ap = argparse.ArgumentParser()
ap.add_argument('--dry', action='store_true')
ap.add_argument('--label', default='bottle')
ap.add_argument('--margin', type=float, default=0.30, help='clear floor between bottle edge and path, m')
ap.add_argument('--points', type=int, default=8)
ap.add_argument('--laps', type=int, default=1)
ap.add_argument('--shape', choices=('circle', 'figure8'), default='circle')
args = ap.parse_args()

rclpy.init()
n = Node('circle')
s = {}
n.create_subscription(Odometry, '/state', lambda m: s.__setitem__(
    'p', (m.pose.pose.position.x, m.pose.pose.position.y)), 10)
def on_cmd(m):
    if abs(m.linear.x) > 1e-3 or abs(m.angular.z) > 1e-3:
        s['moving'] = time.time()
n.create_subscription(Twist, '/cmd_vel', on_cmd, 10)
n.create_subscription(String, '/eye/objects', lambda m: s.__setitem__('obj', json.loads(m.data)), 10)
for d in (DurabilityPolicy.TRANSIENT_LOCAL, DurabilityPolicy.VOLATILE):
    n.create_subscription(OccupancyGrid, '/costmap', lambda m: s.__setitem__('cost', m),
                          QoSProfile(depth=1, durability=d, reliability=ReliabilityPolicy.RELIABLE))
pub = n.create_publisher(PoseStamped, '/goal', 10)
loop_pub = n.create_publisher(Path, '/eye/loop', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                                              reliability=ReliabilityPolicy.RELIABLE))


def spin(t):
    end = time.time() + t
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.02)


# Average a few seconds of detections so a flicker doesn't move the loop.
seen = []
end = time.time() + (10 if args.shape == 'figure8' else 4)
while time.time() < end:
    s.pop('obj', None)
    spin(0.3)
    if 'obj' in s:
        seen.append([o for o in s['obj']['objects'] if o['label'] == args.label and o['confidence'] >= 0.4])
counts = [len(x) for x in seen]
if not seen or max(counts) == 0:
    sys.exit(f'no {args.label} detected')
# The most bottles seen at least twice: a bottle half behind another one flickers, and the
# most common count then misses it.
k = max([c for c in set(counts) if counts.count(c) >= 2] or [max(counts)])
frames = [sorted(x, key=lambda o: o['x']) for x in seen if len(x) == k]   # same order in each
bottles = []
for i in range(k):
    xs = sorted(f[i]['x'] for f in frames); ys = sorted(f[i]['y'] for f in frames)
    rs = [f[i].get('radius', 0.08) for f in frames]
    bottles.append((xs[len(xs) // 2], ys[len(ys) // 2], max(rs)))
if 'p' not in s or 'cost' not in s:
    sys.exit('no /state or /costmap yet')
cx = sum(b[0] for b in bottles) / k
cy = sum(b[1] for b in bottles) / k
R = max(math.hypot(b[0] - cx, b[1] - cy) + b[2] for b in bottles) + args.margin + 0.105
m = s['cost']; i = m.info


def cost(x, y):
    c, r = int((x - i.origin.position.x) / i.resolution), int((y - i.origin.position.y) / i.resolution)
    if not (0 <= c < i.width and 0 <= r < i.height):
        return 100
    return m.data[r * i.width + c]


rx, ry = s['p']
print(f'{k} {args.label}(s): ' + ', '.join(f'({b[0]:.2f}, {b[1]:.2f})' for b in bottles))
if args.shape == 'circle':
    start = math.atan2(ry - cy, rx - cx)           # begin at the point nearest the robot
    pts = [(cx + R * math.cos(start + 2 * math.pi * j / args.points),
            cy + R * math.sin(start + 2 * math.pi * j / args.points), (cx, cy))
           for j in range(1, args.points + 1)]
    print(f'robot ({rx:.2f}, {ry:.2f}); loop centre ({cx:.2f}, {cy:.2f}), radius {R:.2f} m')
else:
    if k != 2:
        sys.exit(f'a figure 8 needs 2 {args.label}s, saw {k}: put them side by side as Reachy sees them')
    A, B = bottles
    phi = math.atan2(B[1] - A[1], B[0] - A[0])    # from A to B
    mid = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
    gap = math.hypot(B[0] - A[0], B[1] - A[1]) - A[2] - B[2]
    pts = []                                       # (x, y, the centre a blocked point slides to)
    for b, turn, sign in ((B, math.pi, 1), (A, 0.0, -1)):
        r = b[2] + args.margin + 0.105
        for j in range(1, 6):                      # five points round it, the gap side left out
            a = phi + turn + sign * j * math.pi / 3
            pts.append((b[0] + r * math.cos(a), b[1] + r * math.sin(a), b[:2]))
        pts.append((mid[0], mid[1], None))         # through the gap, then round the other way
    first = min(range(len(pts)), key=lambda j: math.hypot(pts[j][0] - rx, pts[j][1] - ry))
    pts = pts[first:] + pts[:first]
    print(f'robot ({rx:.2f}, {ry:.2f}); figure 8 through ({mid[0]:.2f}, {mid[1]:.2f}), '
          f'gap between the {args.label}s {gap:.2f} m')
bad = []
fixed = []
for j, (x, y, centre) in enumerate(pts, 1):
    # A blocked waypoint slides towards the centre until it is free, but never closer to a bottle
    # than its edge + the robot's radius + 8 cm. The point in the gap stays where it is.
    ux, uy = (0.0, 0.0) if centre is None else (centre[0] - x, centre[1] - y)
    L = math.hypot(ux, uy) or 1.0; ux, uy = ux / L, uy / L
    note = ''
    clear = False
    steps = [0] if centre is None else [0] + [k for a in range(1, 31) for k in (a, -a)]
    for step in steps:                             # in and out by up to 30 cm
        qx, qy = x + ux * 0.01 * step, y + uy * 0.01 * step
        clear = all(math.hypot(qx - b[0], qy - b[1]) >= b[2] + 0.105 + 0.08 for b in bottles)
        if clear and cost(qx, qy) < 50:
            if step:
                note = f'  (moved {"in" if step > 0 else "out"} {abs(step)} cm)'
            break
    c = cost(qx, qy)
    if c >= 50 or not clear:
        bad.append(j); note = '  <- no free spot on this side'
    fixed.append((qx, qy))
    print(f'  waypoint {j}: ({qx:.2f}, {qy:.2f}) cost {c}{note}')
pts = fixed
path = Path(); path.header.frame_id = 'world'; path.header.stamp = n.get_clock().now().to_msg()
for x, y in pts + pts[:1]:
    ps = PoseStamped(); ps.header.frame_id = 'world'
    ps.pose.position.x, ps.pose.position.y = x, y; ps.pose.orientation.w = 1.0
    path.poses.append(ps)
loop_pub.publish(path)
if bad:
    print(f'waypoints {bad} have no free spot: move the bottles towards the middle of the open floor, '
          f'or lower --margin')
    if not args.dry:
        sys.exit(1)
if args.dry:
    print('loop drawn on /eye/loop for RViz; Ctrl-C to quit')
    try:
        while True:
            loop_pub.publish(path); spin(1.0)
    except BaseException:
        pass
if args.dry:
    sys.exit(0)

def send(x, y):
    g = PoseStamped(); g.header.frame_id = 'world'
    g.header.stamp = n.get_clock().now().to_msg()
    g.pose.position.x, g.pose.position.y = x, y; g.pose.orientation.w = 1.0
    pub.publish(g)


for lap in range(args.laps):
    for j, (x, y) in enumerate(pts, 1):
        send(x, y)
        t0 = time.time(); s['moving'] = time.time(); resends = 0
        while True:
            spin(0.2)
            loop_pub.publish(path)
            px, py = s['p']
            d = math.hypot(px - x, py - y)
            if d < 0.15:
                print(f'lap {lap + 1} waypoint {j}/{len(pts)} reached ({px:.2f}, {py:.2f})')
                break
            if time.time() - s['moving'] > 8.0:          # stopped short: the estimate jumped
                if resends >= 3 and d < 0.30:
                    print(f'lap {lap + 1} waypoint {j}/{len(pts)} close enough ({d:.2f} m), moving on')
                    break
                resends += 1
                print(f'  stopped {d:.2f} m short of waypoint {j}; sending it again ({resends})')
                send(x, y); s['moving'] = time.time()
            if time.time() - t0 > 60:
                sys.exit(f'waypoint {j} not reached in 60 s (still {d:.2f} m away); stopping here')
print('loop done')
