# Where we left off (handoff)

Last updated 2026-11-22, branch `camera-bridge-node`. If you are new, paste this whole file into an AI
assistant along with your question, or read it yourself. Then read the root `README.md`,
`docs/setup.md`, `docs/interfaces.md` and `reachy_bridge/README.md`.

## The project in one paragraph

EECS C106A final project, ROS 2 Humble. A stationary Reachy Mini robot is the external camera for a
TurtleBot3 Burger. Reachy sees the TurtleBot and the obstacles (boxes); the TurtleBot adds odometry
(`/odom`) and LiDAR (`/scan`), plans a path around the boxes and drives it. The full stack (simulator,
EKF, planner, controller) already runs in simulation with `ros2 launch eye_bringup sim.launch.py`.
The work now is getting it onto the real robots.

## How the camera gets into ROS

The Reachy Mini SDK needs a newer Python than ROS 2 Humble, so the camera is read by a separate
script on Reachy and sent over TCP:

```
Reachy camera -> reachy_bridge/bridge.py (on Reachy, port 8106) --TCP/Wi-Fi--> camera_bridge_node (ROS) -> /image_raw
```

- `reachy_bridge/protocol.py` is the message format. `src/eye_bringup/eye_bringup/protocol.py` is
  an exact copy (colcon ignores `reachy_bridge/`); a test fails if they differ.
- The client sends `{"type": "next_frame"}` and the bridge replies with one JPEG frame plus a
  `stamp` and `head_yaw`. Asking for each frame stops frames from piling up on the Wi-Fi (before
  this they arrived 1-2 s late). Old and new versions of `bridge.py` / `view_camera.py` do not work
  together.
- `camera_bridge_node` (in `src/eye_bringup`) decodes the JPEG and publishes `/image_raw` (bgr8,
  sensor-data QoS, `frame_id: reachy_camera`). Every 5 s it logs frames received, frames published,
  image age and head yaw.

## What has been tested on the real hardware

| Thing | Result |
|---|---|
| SSH into Reachy and TurtleBot | Works |
| `bridge.py` running on Reachy | Works: `cd ~/reachy_bridge && /venvs/apps_venv/bin/python -u bridge.py` |
| `view_camera.py` on a Mac | Shows live video |
| TurtleBot connecting to the bridge | Got a full JPEG frame (before the `next_frame` change) |
| `camera_bridge_node` vs the real camera | Works, in ROS 2 Humble in Docker on a Mac: ~10 frames/s, images ~0.1 s old |
| Reachy's clock vs the Mac's | Within ~0.05 s |
| `/odom`, `/scan` | **Not tested.** The TurtleBot has no ROS 2 (see below) |
| Head commands (`/eye/head_cmd`) | **Not tried** |

## Known problems

1. **The TurtleBot has no ROS 2.** Raspberry Pi 4 (aarch64), Ubuntu 20.04.5, no `/opt/ros`, no
   workspace. We were told the SD card was "fixed" but don't know what that means. **Keep the working
   card as a fallback, and do not upgrade or reimage the OS without asking the team.** Idea to check
   first: run ROS 2 Humble in Docker on the Pi (the `ros:humble` image), so the OS stays as it is.
2. **The image stamp is not the true capture time.** `bridge.py` takes `time.time()` just before
   `get_frame()`, and the SDK returns its newest buffered frame. Real capture is a bit earlier. The
   stamp also uses Reachy's clock, so the clocks of all machines need to agree.
3. **Big images are slow through ROS.** A raw 1280x720 image is 2.7 MB. A Python subscriber only got
   ~4 frames/s even though the node published ~10. Check this on the real setup before worrying.
4. **No `/camera_info` yet**, so `perception_node` ignores every image. Needs a camera calibration.

## Next steps, in order

1. **TurtleBot, read-only checks.** In the TurtleBot SSH terminal, run the commands below and share the
   output. Ask the staff what was fixed on the card, whether there is a Humble image for it, and
   whether we may install Docker.
   ```bash
   cat /etc/os-release | head -3; uname -m
   df -h / | tail -1; free -h | head -2
   which docker && docker --version
   ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null
   ls ~; ls ~/ember-api 2>/dev/null | head
   systemctl list-units --type=service --state=running | grep -iE "ember|ros|robot"
   ```
2. **Camera calibration -> `/camera_info`.** Script that grabs frames through the bridge while someone
   holds a checkerboard, calibrates with OpenCV, saves a YAML; the node then publishes it. Needs a
   printed checkerboard (inner corner count and square size).
3. **Measure the camera delay.** Point Reachy at a stopwatch and compare with the image stamps. Report
   to workstream C (EKF delay compensation).
4. **Head commands.** Forward `/eye/head_cmd` to the bridge. Test slowly with someone at the robot:
   each command currently also turns Reachy's body back to 0.
5. **Verify `/image_raw`, `/odom`, `/scan` together** once ROS runs on the TurtleBot.

## Which terminal runs what

- **Reachy SSH terminal** (`ssh pollen@<reachy-host>`): `bridge.py`.
- **TurtleBot SSH terminal** (`ssh ember@<turtlebot-host>`): TurtleBot bringup (`/odom`, `/scan`),
  and later the ROS nodes.
- **Laptop terminal**: `git`, `scp` files to Reachy, `view_camera.py`, ROS in Docker for testing.

Copy bridge changes to Reachy from the laptop, then restart the bridge on Reachy:
```bash
scp reachy_bridge/bridge.py reachy_bridge/protocol.py pollen@<reachy-host>:~/reachy_bridge/
```

Test the ROS node from a Mac (Docker, no ROS install). Set `REACHY_IP` in your shell, never in a file:
```bash
docker run -it --rm -e REACHY_IP -v "$PWD:/repo:ro" ros:humble-ros-base bash
# inside:
apt-get update && apt-get install -y python3-opencv
cp -r /repo/src /ws && cd /ws && colcon build && source install/setup.bash
ros2 run eye_bringup camera_bridge_node --ros-args -p host:=$REACHY_IP
```

## Rules

- No IP addresses, passwords or other secrets in the repo. Robot logins are in the team chat.
- Run `pytest` before pushing (62 tests, no ROS needed).
- Don't change a topic in `docs/interfaces.md` without telling the team.
- Check with the team before any OS upgrade or reimage of the TurtleBot.
