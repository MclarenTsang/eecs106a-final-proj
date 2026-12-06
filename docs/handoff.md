# Where we left off (handoff)

Last updated 2026-12-05, on `main`. If you are new, paste this whole file into an AI assistant along
with your question, or read it yourself. Then read the root `README.md`, `docs/setup.md`,
`docs/interfaces.md` and `how_to_connect_to_reachy_robot.md`.

## The project in one paragraph

EECS C106A final project, ROS 2 Humble. A Reachy Mini sits at the edge of the floor and is the
TurtleBot3's external camera. Reachy sees the TurtleBot and the boxes and turns its head to follow
the robot; the TurtleBot adds odometry (`/odom`) and LiDAR (`/scan`), plans a path around the boxes
and drives it. The whole stack runs in simulation (`ros2 launch eye_bringup sim.launch.py`). The
work now is the real robots.

## How it fits together on the real robots

```
Reachy camera -> reachy_bridge/bridge.py (on Reachy, TCP 8106) -> reachy_bridge_node (ROS)
                   -> /image_raw, /camera_info, /eye/head_yaw
perception_node: floor anchor tag -> /eye/camera_pose, robot tag -> /eye/robot_fix
ekf_node: /eye/robot_fix + /odom -> /state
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
| TurtleBot `/odom`, `/scan` over Zenoh | `/odom` about 20 Hz. `/cmd_vel` is NOT tried yet |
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
   disagrees with the camera and the EKF logs "fixes gated out" and resets. Expected; driving fixes it.

## Next steps, in order

1. **Drive the TurtleBot near the iPad** (keyboard teleop, slow) with the head tracker on, and check
   the EKF warnings go away. `/cmd_vel` was blocked on the base station during the carried tests.
2. **Calibrate the camera** (issue #7).
3. **Run the path controller** at low speed with someone ready to stop it (issue #30).
4. **Print and measure the anchors** (issue #5), then switch from `tags_ipad.yaml` to `tags.yaml`.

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
