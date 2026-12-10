# Where we left off (handoff)

Last updated 2026-12-09, on `main`. If you are new, paste this whole file into an AI assistant along
with your question, or read it yourself. Then read the root `README.md`, `docs/setup.md`,
`docs/interfaces.md` and `how_to_connect_to_reachy_robot.md`.

## The project in one paragraph

EECS C106A final project, ROS 2 Humble. A Reachy Mini sits at the edge of the floor and is the
TurtleBot3's external camera. Reachy sees the TurtleBot and the boxes and turns its head to follow
the robot; the TurtleBot adds odometry (`/odom`) and LiDAR (`/scan`), plans a path around the boxes
and drives it. The whole stack runs in simulation (`ros2 launch eye_bringup sim.launch.py`). The
work now is the real robots.

## How it compares with the class labs

The project grows out of Lab 8 (drive around a cone). Every part of that lab has a counterpart here:

| Lab 8 | This project | Where |
|---|---|---|
| YOLO finds the cone in the TurtleBot's own camera; distance from its known size (Z = f W / w) | Reachy's camera finds the tags on the boxes and on the robot; distance from the tag's known size (same idea) | `eye_perception` |
| Robot position from odometry alone; restart bringup to reset `/odom` | EKF fuses Reachy's camera fixes with odometry, so no drift and no restarts | `eye_estimation` |
| Straight line, push waypoints clear of the cone, Bezier corners | A* on an obstacle grid (boxes from Reachy's view + LiDAR), clearance cost, replans when blocked | `eye_planning` |
| Point-offset controller (eq. 21) | The same controller, `FeedbackLinearization`, following the path by progress instead of time; pure pursuit is the default (`controller:=feedback_lin` to switch) | `eye_control/controllers.py` |
| No safety layer | LiDAR slow-down/stop, stop on a stale or uncertain position, back up and replan when stuck | `eye_control` |

Lab 4 (SLAM with Cartographer) isn't used: Reachy's camera gives the robot's position, and the
planner builds its obstacle map live, so there is no map to make first. From Lab 6 only the camera
calibration carries over: same checkerboard method, `tools/calibrate_camera.py` (issue #7).

## How it fits together on the real robots

```
Reachy camera -> reachy_bridge/bridge.py (on Reachy, TCP 8106) -> reachy_bridge_node (ROS)
                   -> /image_raw, /camera_info, /eye/head_yaw
perception_node: floor anchor tag -> /eye/camera_pose, robot tag -> /eye/robot_fix
ekf_node: /eye/robot_fix + /odom -> /state
object_goal_node: /eye/objects + /eye/goal_object + /state -> /goal (a set distance short of the named object)
head_tracker_node: /state -> /eye/head_cmd -> reachy_bridge_node -> bridge.py -> Reachy's head
TurtleBot driver (ROS domain 73) <-> Zenoh (port 7447) <-> base station (ROS domain 106)
```

Everything is started by `ros2 launch eye_bringup robot.launch.py`. The commands, tunnels and Docker
settings for a Mac are in `how_to_connect_to_reachy_robot.md`, section "Mac: ROS in Docker (Colima)".

## What works on the real hardware (tested 2026-12-05)

| Thing | Result |
|---|---|
| Reachy camera into ROS | 9 to 13 images/s at 1280x720 on the Mac, no lag after Wi-Fi dropouts |
| Head commands | Work: commanded and reported yaw agree within a few degrees. Neck to +-45 deg, the body turns for the rest, limit +-155 deg |
| TurtleBot `/odom`, `/scan` over Zenoh | `/odom` about 20 Hz |
| `/cmd_vel` from the base station over Zenoh (2026-12-09, Windows laptop) | **Works**: `tools/turtlebot/cmd_vel_test.py` drove 5.2 cm for 5 cm expected, then stopped. The first runs that day didn't move the robot until it was power-cycled ([turtlebot.md](turtlebot.md#drive-it-from-the-laptop-over-zenoh)) |
| **Self-driving, Reachy guiding the robot** (2026-12-09, Windows laptop, Docker) | **Works**, with clock workarounds (Known problems 8). Goal 0.5 m away: reached in 6 s, 3 cm off. Goal 38 cm short of a bottle: reached. Loop around two bottles (`tools/turtlebot/drive_loop.py`): 4 of 8 waypoints, then stopped when the robot hid floor tag 0 from Reachy. See "2026-12-09 session" below |
| **Full loop around two bottles** (2026-12-09 evening, Mac, Docker, default time limits) | **Works**: 8 of 8 waypoints in 46 s (about 4 m), 27 cm centre to centre from the nearest bottle. Needed `yolo_period` (YOLO once a second) and `planner_lidar:=false`. See "2026-12-09 evening" below |
| **Figure 8 around two bottles** (2026-12-09 evening, Mac) | **Works**: 12 of 12 waypoints in 50 s, `drive_loop.py --shape figure8`, map widened to 2.6 x 1.6 m, `fix_timeout:=12`. See "Figure 8" below |
| Floor anchor -> camera pose -> robot fix | Works with tag 10 shown on an iPad lying flat (`tags_ipad.yaml`), about 10 fixes/s |
| McLaren's head tracker following a carried robot | Works with `reachy_pivot` set: kept about 9 fixes/s while the iPad went in and out of view |
| Tag-follow mode (`tag_follow:=true`) | Works: keeps the robot's tag centred in the image. A stand-in needing no anchors, off by default |

Measured: robot tags 8 cm, iPad tag 17 cm (black square, edge to edge). Reachy's pivot for the
2026-12-05 setup: `reachy_pivot:=-0.316,-1.046` (redo with `tools/fit_pivot.py` if Reachy or the iPad
moves).

Run used on 2026-12-05 (head tracker, iPad anchor):

```bash
ros2 launch eye_bringup robot.launch.py reachy_host:=192.168.5.2 head_tracker:=true \
  reachy_pivot:=-0.316,-1.046 camera_pose_max_age:=30.0 \
  tags_file:=<repo>/src/eye_perception/config/tags_ipad.yaml \
  camera_file:=<repo>/src/eye_perception/config/camera.yaml
```

(`192.168.5.2` is how Colima containers reach the Mac, through the SSH tunnels. On Linux with ROS
installed, use Reachy's address instead.)

## Field map (a live page of what the robots know)

`field_map:=true` on `robot.launch.py` starts `field_map_node`. It draws the LiDAR map (built at the
EKF pose, so with poses from Reachy's camera), what Reachy sees, the objects YOLO detected with their
names and coordinates, the robot, its trails and the plan, and serves them as a web page with
Reachy's camera picture and a search box. It works with `autonomy:=false` too.

```bash
ros2 launch eye_bringup robot.launch.py ... field_map:=true field_map_host:=0.0.0.0
```

(plus your usual arguments). Then open `http://127.0.0.1:8770/` in a browser on the laptop.

- **In Docker** the page is only reachable from the host if the container was started with the port
  published: add `-p 127.0.0.1:8770:8770` to the `docker run` line in [setup.md](setup.md), and launch
  with `field_map_host:=0.0.0.0` as above (inside a container `127.0.0.1` is the container itself).
  Outside Docker leave `field_map_host` at its default `127.0.0.1`, so only this computer can open the
  page. The page has no password: with `0.0.0.0` on a machine that is not behind Docker's port
  publishing, anyone on the network can see the camera picture, and with `field_map_drive:=true`
  they can also drive the robot. Open the page by IP address or `localhost`: the server refuses
  other host names (this blocks DNS rebinding).
- **Search**: type a name (`bottle`) and press Locate. Every detected object whose name contains the
  text is ringed on the map and listed with its `world` coordinates. Locate never moves the robot.
- **Detected objects** come from `/eye/objects` (labelled; needs `yolo_model:=<weights file>` on the
  launch, `ros2 launch eye_bringup robot.launch.py --show-args` lists the other `yolo_*` arguments).
  They disappear from the map 3 s after the last message.
- **Drive to it** is hidden unless you add `field_map_drive:=true`. It publishes the typed name on
  `/eye/goal_object`, which `object_goal_node` turns into a `/goal`: **the robot drives** if the
  controller is running. Stop publishes an empty name, which cancels that goal. The line under the
  search box is `/eye/goal_status`.
- `field_map_port` (default `8770`) changes the port; `0` turns the page off. If the port is taken the
  node says so and carries on without the page.

The same picture is still written to `<field_map_dir>/map.png` twice a second, with a bare viewer
`index.html` next to it, for when publishing a port is not possible: give a folder inside the repo
mount (`field_map_dir:=/ws/field_map` in the Windows recipe, `/repo/field_map` in the Mac/Colima
recipe in [how_to_connect_to_reachy_robot.md](../how_to_connect_to_reachy_robot.md)) and open
`field_map/index.html` on the host. The folder is git-ignored.

Two more arguments. `field_map_margin` (default `1.5`) is the room shown round the arena, in m:
the camera can stand up to 1.4 m outside the arena edge, and it is drawn at the picture's edge,
labelled "Reachy (off map)", if it is further out than the margin. `field_map_camera:=true` also
puts a thumbnail of `/image_raw` into `map.png` (the web page shows the camera either way). Layers
and colours are in [simulator.md](simulator.md#field-map); `tools/draw_field_map.py` draws the same
picture from a recording, and `tools/field_map_demo.py` serves the page from the simulator with no
ROS at all.

**Not tested on the real robots yet.** Tested on 2026-12-09 in a ROS Humble container with
`sim.launch.py scenario:=search auto_goal:=false field_map_drive:=true` and the port published: the
page, map, object list, Locate, Drive to it (the simulated robot drove to the bottle), the goal
status line, and the camera picture from a stand-in `/image_raw` publisher. Never tried: real YOLO
detections, Reachy's real camera stream, and Drive to it with the real TurtleBot.
Things to check on the first run with the robots: that the page opens through the published port
and the camera picture is live, that detected objects sit where the real objects are, that the LiDAR walls line up with the taped arena (a wrong `laser_x`,
`laser_y` or `laser_yaw` shows as doubled or smeared walls), and that the view wedge points where
the camera really looks.

## Field map beside a stack that is already running

Reachy's camera bridge (`reachy_bridge/bridge.py`, port 8106) serves one client at a time. A second
`robot.launch.py` with `reachy_host:=...` would take the camera away from the stack that is driving.
So when a stack is already running in a container (for example a self-driving test started from
`main`, without the field map), don't launch a second one: attach the page to it.

```bash
bash tools/field_map/attach.sh <ros-container>      # then open http://127.0.0.1:8770/
bash tools/field_map/attach.sh stop                 # when done
```

Run it from a checkout that has the field map. It mounts that checkout read-only and builds it
inside the new container, which takes about a minute.

It starts two containers. `eye-fieldmap-dash` joins `<ros-container>`'s network and ROS domain and
runs only `field_map_node`, so it reads the topics that stack already publishes (`/image_raw`,
`/state`, `/odom`, `/scan`, `/eye/...`, `/plan`, `/goal`). It opens no second connection to Reachy or
the TurtleBot. Drive is off, so the node creates no publisher: it cannot send a goal or a velocity.
It talks DDS over loopback UDP only (`tools/field_map/udp_only.xml`): the two containers share a
network but not `/dev/shm`, and with `ROS_LOCALHOST_ONLY=1` Fast DDS would add shared memory, so the
script does not set it. A container that shares another's network can't publish ports, hence the
second container, `eye-fieldmap-fwd`, which forwards `127.0.0.1:8770` to the page.

- **The page stops** when `<ros-container>` is removed or recreated. Run `stop`, then attach again.
- **Needs Fast DDS** (the Humble default) in the running stack, and the target container needs its
  own IP address (not host networking).
- **CPU** for the page is capped at 1.5 cores. In the run below the camera picture refreshed about
  once a second, while pose and objects stayed under 0.3 s old.
- **Objects** appear only if the running stack has the object detector (YOLO) installed.

Tested on 2026-12-09 on Windows with Docker Desktop, attached to a stack driving the real TurtleBot
with Reachy's camera: the camera picture, robot pose, camera pose, LiDAR map, goal, plan and two
detected bottles all showed, and the Drive route answered 404. **Not tested** on macOS/Colima, or on
Linux with a host-network container.

## What the 2026-12-09 live run taught us

- **Watching without driving.** To see the TurtleBot's LiDAR and odometry on the page with no way to
  move it, run the base-station Zenoh bridge with `tools/zenoh/listen_only.json5` instead of the
  normal config, and launch with `autonomy:=false field_map:=true` and no `reachy_host`. Worked
  2026-12-09: `/scan` about 10 Hz, `/odom` about 20 Hz, and no `/cmd_vel` topic existed in the
  container.
- **No camera fix, no LiDAR layer.** `ekf_node` publishes `/state` only after the first camera fix of
  the TurtleBot's tag. Without Reachy (or before the tag is seen) the page shows no robot and no LiDAR
  map, even though `/scan` and `/odom` arrive. That is expected, not a broken link.
- **No floor tag in view meant no objects.** `perception_node` runs the object detector only while
  it has a camera pose, and it used to drop the pose 1 s after the last anchor
  (`camera_pose_max_age`). When the TurtleBot parked on the floor tag and a person stood in front of
  it, the page went to "No objects detected" and "Reachy sees from ... 185 s ago", although the
  detector had found two bottles a minute earlier. The default is now `camera_pose_max_age:=0.0`:
  keep the last pose until an anchor is seen again (a positive value is still a limit in seconds).
  With the head tracker the kept pose follows the head yaw only if `reachy_pivot` is set. If Reachy
  itself is moved, show it an anchor again. Tested in the unit tests only, not yet on the robots;
  a stack started from an older checkout needs `camera_pose_max_age:=100000` for the same effect.
- **One viewer on Reachy's camera.** The bridge serves one client, so don't start a second stack to
  get a page: see [the section above](#field-map-beside-a-stack-that-is-already-running).
- **The Docker Desktop clock on Windows can drift.** On this laptop (Docker Desktop on WSL 2, VM clock
  source `tsc`) the container clock ran about 2.5 % slow and was stepped forward 0.6-1.3 s every
  15-30 s. Effects seen: `reachy_bridge_node` dropped about 57 % of camera frames (it drops frames
  whose age is outside -0.1..1.0 s), and `ekf_node` published no `/state` because odometry looked
  stamped in the future (`future_stamp_tolerance` is 0.05 s). Restarting Docker Desktop did not fix
  it. The driving run that day went ahead with `future_stamp_tolerance` raised to 2 s on the EKF and
  the controller. Check for it with `cat /sys/devices/system/clocksource/clocksource0/current_clocksource`
  inside any container. A proper fix (another clock source) has not been tried.
- **The TurtleBot's Zenoh bridge does not come back after a power cycle.** Start it again as in
  [What was fixed on 2026-12-05](#what-was-fixed-on-2026-12-05-so-you-dont-hit-it-again), step 1
  (`ember_bridge.sh`; also [setup.md](setup.md#turtlebot-link-its-ros-driver-to-the-base-station-zenoh)).

## Head tracker vs tag-follow: which is which

- **`head_tracker_node` (McLaren's, workstream C)** points the head at where the robot is in the
  room, from the EKF. Needs a floor anchor, measured tag sizes, odometry and `reachy_pivot`. This is
  the real one: the controller needs the robot's (x, y), not just "keep it in view".
- **`tag_follow_node` (new, 2026-12-05)** keeps the robot's tag in the middle of the image. No
  anchor, no EKF. Built as a stand-in while no anchor was set up. Use it for demos or when the
  anchors are missing. Launch with `tag_follow:=true` (the head tracker stays off: both send
  `/eye/head_cmd`).

## What was fixed on 2026-12-05 (so you don't hit it again)

1. **Images dropped inside ROS** (0.6/s instead of 9): Docker's 64 MB `/dev/shm` is too small for
   2.7 MB images. Run the ROS container with `--shm-size=1g`, and start image nodes with the Fast DDS
   profile the launch file sets.
2. **Lag that never drained after a reconnect**: the bridge pushed frames before the client's first
   `next_frame`, and those stayed in flight for good (frames 1 to 4 s late, all dropped as too old).
   Now the bridge waits for the first request. `reachy_bridge_node` logs dropped frames and their
   age every 5 s.
3. **Head tracker lost the robot whenever the anchor left the view**: it needed `reachy_pivot` and a
   longer `camera_pose_max_age` (new launch argument) so the camera pose follows the head yaw.
4. **Head whipped around after Reachy was off for a while**: the lost-robot sweep kept widening. Now
   capped at 60 deg either side (`SWEEP_MAX` in `head_tracker.py`).

## 2026-12-07 session: keyboard driving with McLaren's head tracker

What happened, in order, so the next session doesn't repeat it:

1. **`ember_bridge.sh` wasn't running** although the TurtleBot's ROS driver was (the driver starts on
   boot; the Zenoh bridge doesn't). Check `ss -tln | grep 7447` on the robot, start it with
   `cd ~/zenoh && bash ember_bridge.sh`.
2. **After a wake-up Reachy looks level,** not at the floor: the floor tags were out of view. Before
   starting the camera bridge, tilt the head down (the bridge keeps the tilt it starts with):
   `curl -X POST localhost:8000/api/move/goto -H "Content-Type: application/json" -d
   '{"head_pose": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0.30, "yaw": 0}, "duration": 2.0}'`
   on Reachy (pitch 0.30 rad, about 17 deg down).
3. **The iPad tag couldn't be read at night:** the ceiling light reflected off the screen (tag
   blacks read mid-grey). Robot tag 0 taped flat on the floor worked instead:
   `tags_floor_tag0.yaml` (anchor 8 cm, robot keeps tags 1-4). Pivot for that setup:
   `reachy_pivot:=0.571,0.487`.
4. **McLaren's tracker turned the head away from the robot at start-up** (base_facing started at
   90 deg, really -145). Fixed in a4202e7: base_facing now comes from the head yaw at the first
   anchor sighting.
5. **After that the head followed the driving robot,** ~10 fixes/s, steady to 5 mm when still.
6. **But the EKF disagrees with odometry while driving** (see Known problems 5).
7. **Reachy's head sank and stopped obeying** after ~40 min (pitch 16 -> 34 deg, goto accepted but
   no motion; the daemon still said "running", motors "enabled"). Likely overheated or overloaded
   head motors. Turned off to cool.

## 2026-12-09 session: first self-driving runs from the Windows laptop

The whole chain ran on the real robots for the first time: Reachy's camera -> perception -> EKF ->
planner -> controller -> Zenoh -> wheels. Setup, in the order it was done:

1. **Robot:** container started with `drive.sh` (needs the password), its Zenoh bridge with
   `ember_bridge.sh`. Checked the link with `tools/turtlebot/cmd_vel_test.py` (5.2 cm for 5).
2. **Laptop:** ROS container `eye-drive` and the drive-enabled Zenoh bridge
   ([turtlebot.md](turtlebot.md#drive-it-from-the-laptop-over-zenoh)). Clock workarounds from
   Known problems 8.
3. **Obstacles are untagged objects** (bottles), so perception needs YOLO: `pip install ultralytics`
   (in the container: `apt-get install python3-pip`, CPU-only torch from
   `https://download.pytorch.org/whl/cpu`, and `"numpy<2"` so `cv_bridge` still loads), then
   launch with `yolo_model:=yolov8n.pt` (downloaded on first use). COCO has "bottle" but no "box",
   so a cardboard box is not mapped. Two bottles in line from Reachy merge into one detection: put
   them side by side as Reachy sees them. YOLO on the CPU takes about 7 cores.
4. **Launch** (Reachy's camera must be free; only one client at a time):

   ```bash
   ros2 launch eye_bringup robot.launch.py reachy_host:=<reachy-ip> planner_lidar:=false \
     yolo_model:=<path>/yolov8n.pt tags_file:=<repo>/src/eye_perception/config/tags_course.yaml \
     camera_file:=<repo>/src/eye_perception/config/camera.yaml
   ```

5. **Goals:** `ros2 topic pub --once /goal geometry_msgs/msg/PoseStamped "{header: {frame_id:
   world}, pose: {position: {x: 0.6, y: 0.5}, orientation: {w: 1.0}}}"`, or RViz's **2D Goal Pose**
   (`rviz2 -d src/eye_bringup/rviz/eye.rviz` publishes it on `/goal`), or a loop around the
   bottles with `tools/turtlebot/drive_loop.py` (`--dry` first; it draws the loop on `/eye/loop`).
   A goal inside an obstacle's margin is refused: aim 30-40 cm short of an object.

Results: a goal 0.5 m away was reached in 6 s, 3 cm off; a goal 38 cm short of a bottle was
reached; the loop around two bottles reached 4 of 8 waypoints, then stopped where the robot hid
floor tag 0 (Known problems 9). Fixes ran at 3-7 a second; the EKF still resets now and then by
6-17 cm, mostly 1.5 m from Reachy.

Lessons:
- Stop the stack fully before relaunching. A `pkill -INT` of `ros2 launch` once left the old nodes
  running, and two controllers were publishing `/cmd_vel`. Check `ros2 node list` shows each node once.
- Run scripts through `docker exec -it`: without `-t`, Ctrl-C closes the terminal but the script
  keeps running in the container, and Python buffers its output so it looks hung.
- `ros2 topic pub` goals have stamp 0; the controller accepts them.

## 2026-12-09 evening: full loop around the bottles from the Mac

Same course and bottles as McLaren's runs, from the Mac (`eye-ros` container, Docker). The loop
script went all the way round: 8 of 8 waypoints, 46 s, about 4 m. Closest to a bottle 27 cm centre
to centre (about 12 cm between the robot's edge and the bottle). 168 camera fixes in the loop, the
longest gap 2.5 s; EKF position std median 1.0 cm, max 3.6 cm; camera fix vs EKF median 4.9 cm.

- **Clock: fine on the Mac.** Robot `/odom` and `/scan` arrived 0.03-0.05 s after their stamps and
  never ahead of the container clock, so none of the Windows workarounds (Known problems 8) were
  needed. All time limits at their defaults.
- **Tag solvers agree.** On the same live frames the new numpy solver (now the default) and OpenCV
  gave the same robot fix within 1 mm and 0.1 deg, and the same camera pose.
- **YOLO on every frame made the fixes late.** On this 4-core container, frames queued behind YOLO
  and robot fixes reached the EKF a median 1.18 s after capture. `fix_input_timeout` is 1.0 s, so
  90% were dropped (11 accepted in 45 s), and the controller kept stopping because its last
  accepted fix was over `absolute_fix_timeout` (4 s) old. It looked like the robot stopping about
  30 cm short of each waypoint for no reason. Fix: `perception_node` `yolo_period` (s between YOLO
  runs, 0 = every frame), set to 1.0 in `params.yaml`. After it: fixes 0.44 s old, none dropped,
  both bottles still detected about once a second.
- **Tall bottles hide the robot.** Reachy's camera is about 44 cm off the floor. In one try the
  robot stopped behind a bottle exactly in line with it from Reachy (111 vs 112 deg) and got no
  fixes, so the controller stopped, as it should. In the run that worked the longest gap was
  2.5 s. See Known problems 10.
- **LiDAR map layer off.** With `planner_lidar:=true` the LiDAR showed an object about 25-70 cm past
  the left bottle that Reachy doesn't see (not identified), and one waypoint had no free spot. It
  also left too little CPU for perception. Run with `planner_lidar:=false`: the planner uses only
  what Reachy sees. The controller's LiDAR safety stop still works, it uses the live `/scan`.
  With the layer off there is no `/lidar_map`, so the EKF's scan matching does nothing either.
- **Carrying the robot smears the LiDAR map.** The wheels don't turn, so the scans are drawn from
  the old pose. Restart `planner_node` to clear its LiDAR map after moving the robot by hand.
- **The controller was restarted by hand with `absolute_fix_timeout:=12.0`** (let it drive up to
  12 s on odometry if Reachy loses it). It never came into play: no gap was over 2.5 s. Not in
  the repo.
- **`pip install ultralytics` breaks `colcon build` for Python packages** (`canonicalize_version()
  got an unexpected keyword argument 'strip_trailing_zero'`: pip upgraded `packaging`). With
  `--symlink-install` changed `.py` files still take effect; new files or entry points need the
  build fixed first.
- Same lesson as McLaren's: check for a second `controller_node` after every restart. A
  `kill -INT` left the launch's controller running twice tonight. `ros2 node list` can also show
  stale nodes; `ps` in the container is the truth.

```bash
ros2 launch eye_bringup robot.launch.py reachy_host:=<reachy-ip> autonomy:=true planner_lidar:=false \
  yolo_model:=/ws/yolov8n.pt tags_file:=/ws/src/eye_perception/config/tags_course.yaml \
  camera_file:=/ws/src/eye_perception/config/camera.yaml
python3 -u /repo/tools/turtlebot/drive_loop.py --dry --margin 0.2   # then without --dry
```

### Figure 8 round the two bottles (same evening)

`drive_loop.py --shape figure8` went round one bottle, through the gap, round the other the other
way and back: 12 of 12 waypoints, 50 s, 4.2 m. Closest 24 cm centre to centre (about 8 cm of floor
between the robot and the bottle). 149 camera fixes, the longest gap 4.0 s; EKF std at most 1.9 cm.

- Bottles side by side as Reachy sees them (one behind the other hides the far one from YOLO),
  about 60 cm apart: the robot plus its keep-out needs a gap of about 36 cm.
- They were near the map's edge, so the map was made bigger instead of moving them: the LiDAR
  showed open floor out to x = 2.6. A loop needs room for both loops inside the map.
- The loops were tighter (`--margin 0.12` instead of 0.2).
- The controller ran with a 12 s camera-fix limit. The longest gap was 4.0 s, right at the
  default 4 s limit, so with the default the robot would likely have paused there.
- After moving bottles, restart `planner_node`: it remembers a bottle's old spot until Reachy sees
  that spot clear, and a spot behind the other bottle never is. (Since 2026-12-10 the planner
  forgets a cell after 20 s out of view, `memory_hold`.)

```bash
ros2 launch eye_bringup robot.launch.py reachy_host:=<reachy-ip> autonomy:=true planner_lidar:=false \
  arena_width:=2.6 arena_height:=1.6 fix_timeout:=12 yolo_model:=/ws/yolov8n.pt \
  tags_file:=/ws/src/eye_perception/config/tags_course.yaml camera_file:=/ws/src/eye_perception/config/camera.yaml
python3 -u /repo/tools/turtlebot/drive_loop.py --shape figure8 --margin 0.12 --dry   # then without --dry
```

Check the floor past the map edge is clear before making the map bigger: the planner treats
everything inside the map that Reachy hasn't marked as an obstacle as floor it may drive on.

## 2026-12-10: drive to a named object, from the field map page

Pick an object on the field map page (`field_map_node` with `drive:=true`) and press Drive: the
robot stops with its front about 2 cm from the object and the page shows a green "Success!" line.
Laptop and apple both ended 6 cm away.

- **YOLO objects stay on the map 20 s** after they were last seen (`yolo_hold`,
  obstacle_memory.py). Before it was 2 s: the robot drove between Reachy and a phone, the phone
  dropped off the map and the robot ran it over (a phone is below the LiDAR). An object the robot
  is standing on is dropped at once, and one seen only once is dropped after 5 s.
- **`yolo_conf` is 0.45** (was 0.35; the goal picker's `min_confidence` matches). At 0.2-0.3 low
  confidence misreads piled up into big blocked patches. A phone can sit near 0.45: lower it if one
  goes missing.
- **Goal 2 cm short:** object_goal_node's `standoff` (0.02) is now from the robot's front, not its
  centre. The planner reaches such a goal with `goal_margin` 0 within `goal_area` 0.3 m of it (the
  normal 0.18 m keep-out everywhere else), and near the goal the controller stops for the LiDAR at
  `goal_stop_distance` 0.12 m and does not back off. A goal clicked by hand near a box gets the
  same treatment.
- **The planner's map forgets after 20 s** (`memory_hold`). It kept every cell Reachy couldn't see
  forever, so old misreads blocked half the arena long after Reachy's map had dropped them.
- **Use yolov8n, not yolov8s,** on the Mac. yolov8s finds cups and phones with more confidence but
  uses about a core more: fixes arrived 1.1-1.6 s old, past the EKF's 1.0 s limit, the controller's
  last fix aged past its 12 s limit, and the robot planned but never moved (it logs nothing then).
  With yolov8n fixes are about 0.55 s old.

## Known problems

1. **Camera not calibrated.** `camera.yaml` is a placeholder (f = 828 px, no distortion), so
   distances are a little off. Calibrate with `tools/make_checkerboard.py` (show it full-screen on a
   laptop if there's no printer) and `tools/calibrate_camera.py` (issue #7).
2. **Anchors not printed.** Only the iPad (tag 10) so far; `tags.yaml`'s anchors 10 to 13 are
   placeholders (issue #5).
3. **Reachy's Wi-Fi drops out** now and then, and when the battery runs flat it sinks into its sleep
   pose and goes off the network. After a power-on, wake it before starting the bridge (see the
   connect guide). Its Wi-Fi power saving is still on.
4. **Carried robot = EKF warnings.** When the TurtleBot is carried its wheels don't turn, so odometry
   disagrees with the camera and the EKF logs "fixes gated out" and resets. Expected.
5. **EKF gap while driving: found, two causes (2026-12-07 evening).** Fixes sat a median 12-16 cm
   from the EKF estimate and it reset 17 to 46 times in 3 min. Found by recording bags and replaying
   them through `PoseEKF` offline:
   - **Tag cube was on backwards.** When odometry said forward, the camera said backward (slope
     -0.93); turns agreed. So every fix heading was 180 deg off. The cube is now turned around (tag 5
     faces the way `i` drives). In the replay that alone took the median miss from 12 cm to 1 cm and
     the resets from 17 to 5-7.
   - **Hand-drawn tag 5 was bigger than 8 cm.** In a turn test (robot still at each quarter turn)
     the first drawing put the robot 22 cm off the other faces. Robot tags can now have their own
     `size`; the redrawn tag 5 has `size: 0.086`, found from two turn tests (8 cm put it 12.6 cm
     close, 9.1 cm 9.8 cm far). With 0.086 all four faces agree within ~5 cm, tag 5 within 1 cm
     of the others' average. Print it at 8 cm when there's a printer and drop the `size`.
   - Also learnt: keep the robot well inside the image. At the bottom edge (too close to Reachy)
     only tag 2 was ever detected and fixes dropped to ~0.3/s.
   - After both fixes a keyboard drive had a median 1.3 cm miss and 2 small resets in 60 s. The
     pose fit claimed too little noise, so `params.yaml` now sets perception's `pixel_noise` 3 and
     `heading_noise_deg` 4 (x4 covariance): no resets in a replay of the same drive.
6. **Reported head yaw is ~10 deg off the commanded pan** (e.g. command -22 deg, reported -11).
   Not explained yet; may be the head's roll (~11 deg) mixing into the yaw read from the pose.
7. **Head motors can give out after a long session** (2026-12-07, see above). Rest Reachy between
   long runs.
8. **The Windows laptop's clock is off, and Docker's is worse** (2026-12-09). Three separate faults:
   - **Windows is 0.6 s slow:** its Windows Time service is stopped (`w32tm /resync` says "The
     service has not been started"). The robot syncs to the router, and the router is right.
     Fix, in an admin PowerShell: `Set-Service w32time -StartupType Automatic; Start-Service w32time; w32tm /resync /force`.
   - **Docker Desktop's VM clock runs about 2.5 % slow** and is stepped back every 15-30 s, so it
     is 0-1.8 s off the robot. Switching the VM's clock source to `hyperv_clocksource_tsc_page`
     (`docker run --rm --privileged alpine sh -c 'echo hyperv_clocksource_tsc_page > /sys/devices/system/clocksource/clocksource0/current_clocksource'`)
     and running chrony in a container did not stop the swings (still -0.45..+0.65 s against
     Windows). Not solved.
   - **What it breaks:** the EKF and controller reject sensor data stamped more than 0.05 s ahead
     or 0.5 s behind, and `reachy_bridge_node` drops frames older than 1 s or newer than -0.1 s. With
     the defaults the robot never moves, or pauses a few seconds before each goal.
   - **Workaround used for the 2026-12-09 runs,** in the container's built copy only (not in the
     repo): `future_stamp_tolerance` 2.0, `odom_timeout`/`scan_timeout`/`state_timeout` 1.5 in the
     installed `params.yaml`, and the frame-age window in the installed `reachy_bridge_node.py`
     widened to -2..3 s. Costs a few cm of position error at 0.08 m/s.
   - **On a Mac or Linux machine running ROS natively** none of this should be needed. Check first:
     compare the robot's `/odom` stamps with the local clock (`header.stamp` minus `time.time()`,
     over 20 s). Within about +-0.05 s, keep the defaults.
   - Restarting Docker Desktop crashed it ("initializing Inference manager ... remove ...
     dockerInference" in `%LOCALAPPDATA%\Docker\log\host\com.docker.backend.exe.log`): stale
     zero-byte socket files that Windows can't delete. Fix: quit Docker Desktop, delete
     `Docker\run\dockerInference`, `Docker\run\userAnalyticsOtlpHttp.sock` and
     `docker-secrets-engine\engine.sock` under `%LOCALAPPDATA%` from WSL
     (`wsl -d Ubuntu -- rm /mnt/c/Users/<you>/AppData/Local/...`), start it again.
9. **Floor tag 0 must stay in Reachy's view.** Without it there is no camera pose, so no robot
   fixes, and the controller stops ("robot tags in view but no recent camera pose"). On 2026-12-09
   the loop stopped when the robot drove between Reachy and the tag. Keep routes off the line from
   Reachy to the tag, or add a second anchor.
10. **Tall objects hide the robot from Reachy.** The camera is about 44 cm up, so a bottle blocks
    the robot behind it, and the controller stops after `absolute_fix_timeout` (4 s) with no fix.
    Use short objects (YOLO knows "cup"), put Reachy higher, or keep routes off the line from
    Reachy through each object.

## Next steps, in order

1. **Record the demo loop.** Done once from the Mac on the evening of 2026-12-09 with default time
   limits (above). Before the next run: charge the TurtleBot (11.2 V that evening), find what the
   LiDAR saw past the left bottle, and fix `colcon build` after the YOLO install.
2. **Calibrate the camera** (issue #7).
3. **Run the path controller** at low speed with someone ready to stop it (issue #30). First runs
   done 2026-12-09 (above).
4. **Print and measure the anchors** (issue #5), then switch from `tags_ipad.yaml` to `tags.yaml`.

## Next session: head tracker plus keyboard driving

Before: Reachy plugged in, the iPad back in the same spot, the TurtleBot on the floor near it, and
someone standing next to the robot.

1. **TurtleBot:** start `ember_bridge.sh` as before.
2. **Reachy:** wake it (the head lifts) and start the camera bridge (connect guide, Mac section).
3. **Base station:** the two SSH tunnels, then Zenoh with the normal config, which lets `/cmd_vel`
   through: `bash tools/zenoh/base_station_bridge.sh 192.168.5.2 container:<ros-container>`.
   `ros2 topic info /cmd_vel` should show 1 subscription (the TurtleBot).
4. **Pivot:** if Reachy or the anchor moved, run `python3 tools/fit_pivot.py` (head moves +-20 deg for
   40 s, iPad in view) and use the `reachy_pivot` it prints.
5. **Launch** with the controller off:

   ```bash
   ros2 launch eye_bringup robot.launch.py reachy_host:=192.168.5.2 head_tracker:=true autonomy:=false \
     reachy_pivot:=<x,y> camera_pose_max_age:=30.0 \
     tags_file:=<repo>/src/eye_perception/config/tags_ipad.yaml \
     camera_file:=<repo>/src/eye_perception/config/camera.yaml
   ```

   `autonomy:=false` leaves out the planner and controller. The controller sends a stop on
   `/cmd_vel` every 0.05 s even with no goal, which would fight the keyboard.
6. **Drive**, slowly, within about 1.5 m of the iPad, passing near it now and then. Either the usual
   commands on the TurtleBot, or keyboard teleop from the base station (needs
   `ros-humble-teleop-twist-keyboard` in the ROS container):

   ```bash
   docker exec -it <ros-container> bash -c 'source /opt/ros/humble/setup.bash && \
     ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.1 -p turn:=0.5'
   ```

   Its default speed (0.5 m/s) is above the Burger's top speed: start at 0.1. `k` stops.
7. **Watch:** `ros2 topic hz /eye/robot_fix` (about 10), the EKF's "fixes gated out" warnings (should
   mostly stop now the wheels turn), and the head following.

## First obstacle run: Reachy guides the TurtleBot around a box

The project's goal: the TurtleBot drives around obstacles using Reachy's camera. Aim for one clean,
recorded run around one or two boxes before the presentation (12/10-12/11), not a full maze.

**Prepare (no robots needed):**

- **Box tags 20 and 21**, 10 cm black square, on top of each box, centred. `python tools/make_tags.py
  --ids 20 21` makes print sheets. Without a printer, draw them with a thick black marker: a 7 x 7
  grid of 1.43 cm cells, white border of at least 1.5 cm around it (`#` = black):

  ```
  tag 20            tag 21
  # # # # # # #     # # # # # # #
  # . # # . # #     # . # . # . #
  # . . # . . #     # # # # # . #
  # . # . . # #     # . . # # . #
  # . # # . . #     # # # # . # #
  # . # . # . #     # # # # # # #
  # # # # # # #     # # # # # # #
  ```

  Both grids were checked with the detector (they read as 20 and 21). Paper, not a screen: screens
  reflect the ceiling light.
- **Measure each box** (footprint w x h, height) into `box_tags` in
  `src/eye_perception/config/tags_course.yaml`. Tag x (its right-hand edge when read) runs along w.
- **Check the EKF gap is gone first** (Known problems 5), or the robot follows a wrong position and
  clips the box.

**Run** (base-station steps 1-4 of "Next session" first; Reachy's head tilted down before the bridge):

1. Floor tag 0 was moved nearer Reachy on the evening of 2026-12-07 (it sat in the robot's way and
   only read 1 frame in 4). `tags_course.yaml` now puts it at (1.611, 1.037, yaw 0.032), shifted so
   the robot reads where it did before. Check: `/eye/camera_pose` near (1.96, 1.42). If not, the
   tag moved: put the robot somewhere fixed, note its pose, move the tag, and shift the anchor so
   the robot reads the same again (the head tracker's `reachy_pivot` moves with it).
2. One box between the robot and where it should go, its tag in Reachy's view.
3. Launch with the planner and controller on:

   ```bash
   ros2 launch eye_bringup robot.launch.py reachy_host:=192.168.5.2 planner_lidar:=false \
     tags_file:=<repo>/src/eye_perception/config/tags_course.yaml \
     camera_file:=<repo>/src/eye_perception/config/camera.yaml
   ```

   Head tracker off for the first run: keep the robot, box and goal all in Reachy's fixed view.
   `planner_lidar:=false` plans around what Reachy sees only. With it on, the LiDAR map also
   blocks the person kneeling by the robot and anything along the wall, and the planner found no
   route at all. The controller still stops for LiDAR obstacles within 0.2 m either way.

4. Check before any goal: `/eye/obstacle_grid` shows the box (RViz, or `rviz:=true`), `/state`
   follows the robot, `ros2 topic hz /eye/robot_fix` about 10.
5. Someone at the robot, ready to lift it or stop the base. Send a goal on the far side of the
   box, inside the arena (x 0.2-1.8, y 0.2-1.3):

   ```bash
   ros2 topic pub --once /goal geometry_msgs/msg/PoseStamped \
     "{header: {frame_id: world}, pose: {position: {x: 0.6, y: 0.5}, orientation: {w: 1.0}}}"
   ```

   Cruise speed is 0.08 m/s (`v_cruise`). To stop: Ctrl-C the launch (the controller sends a last
   stop), or `bash ember_bridge.sh stop` on the TurtleBot.
6. Record it: phone video from above, and `ros2 bag record /state /eye/robot_fix /plan /cmd_vel
   /eye/obstacle_grid` for the report.

**Layout lessons (2026-12-07 evening, first run not sent yet):**

- Tag 20 (10 cm, flat on a 9 cm box) reads in every frame at about 0.75-1.1 m from Reachy. Further
  out it is too squashed; at some angles marker ink glares: turn the box ~45 deg until it reads.
- The robot reads best ~1 m from Reachy with a side facing the camera.
- Lay the course along a wall, not towards it, at least 45 cm out from the wall and anything on the
  floor (the LiDAR is ~17 cm up: it sees shoes and walls, not the 9 cm box):

  ```
  ════════ wall ══════════════════════════════════════
         >= 45 cm
  robot  ->  ~45 cm  ->  box  ->  ~45 cm  ->  goal
  ```

- Goal: ~0.35-0.45 m past the box on the same line. Check its cell on `/costmap` is free before
  sending (cost < 99), and that Reachy sees the robot, box and goal spots.
- A live view (camera with tags outlined) helped a lot with placing things; the scratch script that
  made it is not in the repo. `rviz:=true` showing `/image_raw` does the same on a machine with a
  display.

## Safety

- While `ember_bridge.sh` runs on the TurtleBot, anyone on the same Wi-Fi can send `/cmd_vel`. Stop
  it (Ctrl-C) when nobody is watching the robot.
- Only one base station connects at a time, and only one Reachy bridge client.
- Commands that wake Reachy or run `fit_pivot.py` move the head: tell whoever is near it.

## Rules

- No IP addresses, passwords or other secrets in the repo. Robot logins are in the team chat.
- Run the tests before pushing: `python -m pytest` (repo) and `pytest src/` inside a ROS shell.
- Don't change a topic in `docs/interfaces.md` without telling the team.
- Check with the team before any OS upgrade or reimage of the TurtleBot.
