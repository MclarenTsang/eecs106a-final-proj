# reachy_bridge

Gets Reachy Mini's camera into ROS and ROS's head commands into Reachy. Owner: workstream A.

**Hardware connection notes.** Tested against the robot from a Windows laptop on 2026-11-22 (robot daemon
1.3.0, SDK 1.3.0):
- From the laptop: connecting by IP and reading the head pose work.
- **Camera, end to end:** `bridge.py` running on the robot, with `view_camera.py` in WSL, shows the
  camera. Frames are 1280×720 at about 4 frames per second. See
  [how_to_connect_to_reachy_robot.md](../how_to_connect_to_reachy_robot.md).
- The robot's clock was about 7.5 s behind the laptop's, and frame stamps use the robot's clock.
- Head commands have not been tried.

**Since then (2026-11-25, not yet run on the robot):** the frame loop is threaded
(`pipeline.py`) and prints per-stage timings, and the laptop side measures the robot's clock offset.
Both are tested with fakes only. See [Frame rate and clock](#frame-rate-and-clock).

## Why it is not a ROS package

ROS 2 Humble runs on Python 3.10. The Reachy Mini SDK needs a newer Python. So the SDK lives in its
own process and talks to ROS over a TCP socket. Colcon installs the shared protocol module from
this directory. The robot still runs the SDK separately.

```
Reachy Mini SDK  <->  bridge.py (Python 3.11+)  <== TCP 8106 ==>  ROS node (Python 3.10)  <->  topics
```

## Files

| File | What it is |
|---|---|
| `protocol.py` | The wire format, plus `ClockSync` for the robot's clock offset. Standard library only, so both sides import the same file. Tested. |
| `pipeline.py` | The bridge's frame loop: grab, encode and send in separate threads, with timing stats. No SDK or OpenCV in it. Tested with fakes. |
| `bridge.py` | SDK side: connects to Reachy and runs `pipeline.py` with the real camera and OpenCV. Obeys head commands. With `--mode`, runs `head_control.py` as well. |
| `head_control.py` | The shared camera, the head controller (follow, scan, manual) and the operator port, for `bridge.py --mode`. No SDK in it. Tested with fakes. |
| `view_camera.py` | Laptop side, for testing: shows the frames, and prints frame rate, clock offset and frame age. Takes the robot's IP. |
| `follow_tags.py` | Runs on the robot: turns Reachy's head and body to keep the TurtleBot's ArUco tags centred. No ROS needed. See [Follow the TurtleBot's tags](#follow-the-turtlebots-tags). Tested in `tests/test_follow_tags.py` and on the robot. |
| `requirements.txt` | For the bridge's own virtual environment. |

## Run

**On the robot (the team's setup).** The robot reads its camera locally, so nothing extra is needed.
Full steps, including Windows/WSL, are in [how_to_connect_to_reachy_robot.md](../how_to_connect_to_reachy_robot.md):

```bash
ssh pollen@<robot-ip> 'mkdir -p ~/eye-deploy'
scp -r reachy_bridge pollen@<robot-ip>:~/eye-deploy/
ssh -t pollen@<robot-ip> 'cd ~/eye-deploy/reachy_bridge && /venvs/apps_venv/bin/python bridge.py'
python reachy_bridge/view_camera.py <robot-ip>          # on your laptop, to check frames arrive
```

## Follow the TurtleBot's tags

`follow_tags.py` makes Reachy track the TurtleBot by its ArUco tags (DICT_5X5_250, 80 mm, ids 0
front, 1 left, 2 back, 3 right). It runs on the robot, so no video crosses the Wi-Fi, and it needs
no map, anchors or ROS. Tested on the robot on 2026-12-03 with the TurtleBot driving around: about
28 updates a second, the tag on average 1.4° from the image centre, and it switched tags by itself
as the TurtleBot turned.

**Copy it to the robot** (once, and again after any change). It imports `bridge.py`, which needs
`pipeline.py`, `protocol.py` and the `reachy_bridge/` package beside it:

```bash
ssh pollen@<robot-ip> 'mkdir -p ~/follow'
scp -r reachy_bridge/bridge.py reachy_bridge/pipeline.py reachy_bridge/protocol.py \
       reachy_bridge/follow_tags.py reachy_bridge/reachy_bridge pollen@<robot-ip>:follow/
```

**Run it** from the laptop. Ctrl-C stops it, sends the head back to where it started and turns the
motors off:

```bash
ssh -t pollen@<robot-ip> "cd ~/follow && /venvs/apps_venv/bin/python -u follow_tags.py --ids 0 1 2 3"
```

Use the robot's Wi-Fi address. SSH over Tailscale (`pollen@reachy-mini`) hung on 2026-12-03.
Only one program can drive the head, so stop `bridge.py` first and never run two copies.

| Option | What it does |
|---|---|
| `--dry-run` | Watch only: prints what it sees and would do, sends no motor commands. Use it to check the tags are visible. |
| `--duration 60` | Stop by itself after 60 s. |
| `--no-body` | Keep the body still and turn only the head. It reaches much less far (see below). |
| `--max-yaw-speed 80` | Gentler turns. Defaults: head 150°/s, pitch 100°/s, body 90°/s (`--max-body-speed`). |
| `--pan-limit 90` | How far the body may turn from where it started, either way (degrees). |

Every half second it prints a status line:

    fps 30.8 det 11ms roi ids 3 err 0.6 deg | meas 33.1 10.9 goal 36.1 2.6 cmd 36.1 2.6 body 36.1 bias 1.8 -8.7 | tracking

`fps` is frames processed per second (the camera's limit is 30), `det` the detection time, `roi` or
`full` where it searched, `ids` the tags seen, `err` how far the tags sit from the image centre.
Yaw values are relative to the body's starting direction; pitch is absolute, positive looking down.
The state is `tracking`, `holding` (lost for under `--hold` s) or `searching` (a slow sweep).

**If it fails with `Auto connection: both localhost and network attempts failed`**, Reachy's
daemon has hung: it accepts connections but never answers. This happened once on 2026-12-03.
Restart it (the user `pollen` has passwordless sudo), then run the follower again:

```bash
ssh pollen@<robot-ip> "sudo systemctl restart reachy-mini-daemon; sleep 15; curl -s -X POST 'localhost:8000/api/daemon/start?wake_up=false'"
```

Power-cycling Reachy also works.

**Why it works the way it does** (all measured on the robot):
- **Detection speed.** The camera gives 30 fps, but finding tags in a full 1280×720 frame takes
  200 ms on the robot's computer. So once it has the tag it searches only a small full-resolution
  patch around the last sighting (8–17 ms), and falls back to the whole frame at half size (about
  30 ms). Other programs left running on the robot slow this down noticeably.
- **The body has to turn.** The head's reach to the side shrinks as it tilts down: looking 35° down
  at a floor robot, it turned only 15° of the 38° it was told. So the body turns toward the
  TurtleBot and the head stays within ±25° of it.
- **The head lands short.** The real head pose differs from the command by several degrees (up to
  about 13° in pitch). The follower aims from the head pose the robot measured when each frame was
  taken (about 0.1 s earlier, `--latency`), plus where the tag sits in the image. A slow correction
  (`bias` in the status line) absorbs the steady difference. Aiming from the command instead made
  the head overshoot and swing back and forth.

## Following and searching with `--mode`

Not run on the robot yet; tested with fakes only. `follow_tags.py` and `preview_stream.py` each open
the camera, so they cannot run next to the bridge. `bridge.py --mode` does all three jobs in one
process, through `head_control.py`:

```bash
/venvs/apps_venv/bin/python bridge.py --mode follow            # any follow_tags.py flag works too
/venvs/apps_venv/bin/python bridge.py --mode follow --ids 0 1 2 3 4 --no-body
```

One thread reads the camera and hands each frame to the tag follower, the ROS stream and the operator
stream. One 50 Hz loop is the only thing that moves the head, in one of three modes (`--mode` is the one
it starts in and returns to when the operator leaves):

| Mode | Head does |
|---|---|
| `follow` | Keeps the TurtleBot's tags centred, exactly as `follow_tags.py` does (same flags and limits). Holds when the tag is lost, then sweeps. `--no-pitch` keeps the pitch at `--start-pitch`. |
| `scan` | Steps across the pan range and stares: a stop every `--scan-step` degrees (25), `--scan-dwell` seconds (2.5) at each from when the command arrives, back and forth, at `--scan-pitch` (default `--start-pitch`). |
| `manual` | Holds an aim that the operator sets with `look` and `nudge`. |

Switching modes never jumps: all modes share the follower's speed limits, pan range and body following.
On the way back to `follow` the head returns to where the follower last saw the tag (the TurtleBot
has not been sent anywhere while the head was away), holds for `--hold` seconds, then sweeps around
that. If it never saw a tag it sweeps from where it is. Ctrl-C or SIGTERM returns the head and body to
where they started and disables the motors.

**Operator port.** The bridge listens on `127.0.0.1:8107` on the robot (one client; frames about 6 per
second, at most 960 px wide, with the head pose and whether the head is moving; messages `mode`, `look`,
`nudge`, `target`; see `protocol.py`). The laptop reaches it through a tunnel:

```bash
ssh -N -L 18107:127.0.0.1:8107 pollen@<robot-ip>
```

If the port is taken (usually `preview_stream.py` left running) the bridge says so and exits. A `target`
from the operator is passed to the ROS client and the head goes back to `follow`.

**ROS side.** `head_cmd` from ROS is ignored in this mode (logged once). Frame headers gain `head_pitch`,
and `head_yaw` and `head_pitch` are the head pose at the frame's exposure, not the 20 Hz poll.

**Known limits.**

- ROS's camera-pose model between anchor-tag sightings only accounts for yaw, so any pitch change the
  head makes (follower tracking up and down, `scan --scan-pitch`, the up and down arrows in manual) can
  leave the camera pose off until an anchor tag is seen again. The safe setting is fixed pitch: run
  with `--no-pitch` and leave `--scan-pitch` unset.
- ROS can only place an object on the floor if it knows the camera pose for that frame: an anchor tag
  in the same view, or one seen within `camera_pose_max_age` (a `robot.launch.py` argument, 1 s by
  default). With a measured `reachy_pivot` a longer age is fine: the 2026-12-05 hardware run used
  `camera_pose_max_age:=30.0` (docs/handoff.md). If the mission node reports that it could not tell
  where the camera was looking, that is why.
- Do not combine `--mode` with `--scale`: the operator's box is in full-resolution pixels.

**The whole search, end to end** (three terminals on the laptop, one on the robot):

```bash
# robot
/venvs/apps_venv/bin/python bridge.py --mode follow --no-pitch --ids <TurtleBot tag ids>
# laptop: tunnel to the operator port
ssh -N -L 127.0.0.1:18107:127.0.0.1:8107 pollen@<robot-ip>
# laptop: the search page (see docs/demo-audit.md for the model download)
python tools/preview_reachy_vision.py --model-dir <owlv2 dir>
# laptop, in ROS: the usual stack with head_tracker:=true (perception then expects a moving camera;
# the tracker's own head commands are ignored by the bridge) and, as in docs/handoff.md,
# reachy_pivot:=<x,y> camera_pose_max_age:=30.0; plus the mission node
ros2 run eye_mission voice_rehearsal --ros-args -p target_source:=operator     -p goal_topic:=/goal -p plan_topic:=/plan
```

Type the object in the page and press Find. The head scans (or you steer it in Manual); when the
object is isolated on two still frames the page sends it, the head goes back to the TurtleBot, and
the mission node publishes the goal 0.30 m short of the object.

## Frame rate and clock

**Frame rate.** The first bridge did everything in one loop per frame: grab, encode a 720p JPEG on
the robot's small computer, read the head pose, send. That gave about 4 frames per second, and
nothing showed which step was slow. Now each step has its own thread, and the bridge prints a line
every 5 s:

    sent 14.8 fps (dropped 0.2) | grab 33 ms, yaw 4 ms, encode 120 ms, send 9 ms

What to do with that line:

| Slowest stage | Try |
|---|---|
| `encode` | `--encoders 3` (the robot has 4 cores), or `--quality 70`. `--scale 0.5` is fastest but shrinks the tags, which perception needs large. |
| `send` | The Wi-Fi is the limit. Lower `--quality`, or move the router closer. |
| `grab` near 33 ms | That's the camera's own 30 fps: as good as it gets. |
| `yaw` | A slow daemon. It no longer holds frames up; it only makes `head_yaw` staler. |

**Clock.** Frame stamps come from the robot's clock. The laptop now pings the bridge once a second
(`sync_req` / `sync_rep`) and `protocol.ClockSync` works out the offset the way NTP does, to within
half the quickest round trip. `view_camera.py` prints it with the true frame age:

    14.6 fps | robot clock -7.512 s (±4 ms) | frame age 182 ms

The frame age is the capture-to-laptop delay workstream C needs (SPEC 6.3). The ROS node that
publishes `/image_raw` and stamps each image with
`sync.to_local(header['stamp'])`, so the EKF never sees the robot's clock. Fixing the robot's own
clock (NTP or chrony on the robot) is still worth doing, but the stamps no longer depend on it.

**On a laptop.** Connecting was checked from Windows; head commands remain untested on hardware. Receiving the
camera on a laptop needs extra GStreamer setup; see [Camera](#camera).

```bash
python3.12 -m venv ~/reachy-venv && source ~/reachy-venv/bin/activate
pip install -r reachy_bridge/requirements.txt
python reachy_bridge/bridge.py --reachy-ip <robot-ip>        # or set REACHY_IP
```

**The SDK version must match the robot's.** Read the robot's version from
`http://<robot-ip>:8000/api/daemon/status` (the `"version"` field) and pin the same in
`requirements.txt`. A newer SDK against an older robot gets `HTTP 403` on connect. Our robot runs
1.3.0. Updating it (Reachy Mini Control → ⚙ → System Updates) means changing the pin too.

**Pass the robot's IP.** Without `--reachy-ip`, SDK 1.3.0 finds the robot by multicast, which timed
out from a Windows laptop on a home network. `reachy-mini.local` didn't resolve there either. Get the
IP from the router's device list, and reserve it there so it doesn't change. SDK 1.3.0 has no host
argument, so `bridge.connect()` points its zenoh session at `tcp/<ip>:7447` instead. Newer SDKs get
`host=`.

## Camera

Running the bridge on the robot avoids all of this: the robot reads its camera directly.

On a laptop, the SDK streams the camera over WebRTC. In SDK 1.3.0 that needs the
`reachy-mini[gstreamer]` extra, which needs PyGObject 3.42–3.46: hard to install on Windows, easy on
Linux. Without it, `ReachyMini()` fails with `No module named 'gst_signalling'` and the process hangs
instead of exiting. Updating the robot also helps, since newer SDKs ship GStreamer as Windows wheels.

### The bridge on a Linux or WSL laptop

You only need this to receive the camera on the laptop itself. For Ubuntu 24.04, natively or in WSL 2.
Run from the repo root. Steps 1 and 2 were run in WSL on 2026-11-22. **Steps 3 and 4 have not been
run yet.**

**1. System packages.** GStreamer, GObject introspection, the build tools PyGObject needs, and Rust
for step 3:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  python3-venv python3-dev build-essential pkg-config git \
  libgirepository1.0-dev libcairo2-dev \
  gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gir1.2-gst-plugins-bad-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav gstreamer1.0-nice \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev \
  libssl-dev cargo rustc
```

**2. The SDK with its camera extra.** As in Run above, plus `[gstreamer]`. This builds PyGObject
3.46, which takes about a minute:

```bash
python3.12 -m venv ~/reachy-venv && source ~/reachy-venv/bin/activate
pip install -r reachy_bridge/requirements.txt
pip install "reachy-mini[gstreamer]==1.3.0"
python -c "import gst_signalling, gi; print('ok, PyGObject', gi.__version__)"
```

**3. The `webrtcsrc` element.** SDK 1.3.0 receives the camera with `webrtcsrc`, from the GStreamer
Rust plugins, which Ubuntu doesn't package. Build its `0.12` branch, which matches Ubuntu 24.04's
GStreamer 1.24 and Rust 1.75. The first build takes a while:

```bash
git clone --depth 1 --branch 0.12 https://gitlab.freedesktop.org/gstreamer/gst-plugins-rs.git ~/src/gst-plugins-rs
(cd ~/src/gst-plugins-rs && cargo build --release --locked -p gst-plugin-webrtc)
echo 'export GST_PLUGIN_PATH=$HOME/src/gst-plugins-rs/target/release' >> ~/.bashrc && source ~/.bashrc
gst-inspect-1.0 webrtcsrc | head -5      # should describe the element, not "No such element"
```

**4. Run.** `source ~/reachy-venv/bin/activate`, then
`python reachy_bridge/bridge.py --reachy-ip <robot-ip>`.

**Networking.** WSL's default (NAT) networking reaches devices on the home network: checked from WSL
to the router. The bridge connects out to the robot, so it needs no network changes. A ROS node in the
same WSL reaches the bridge at `localhost:8106`. The TurtleBot is different: its ROS topics
reach the base station through a Zenoh bridge, see
[docs/setup.md](../docs/setup.md#turtlebot-link-its-ros-driver-to-the-base-station-zenoh).

If the robot is updated past 1.3.0, redo step 2 with the new pin. Step 3 may then be unnecessary,
since newer SDKs bring their own GStreamer.

## ROS client

Copy the whole reachy_bridge directory to the robot so the shared protocol package is available.
Start the bridge on Reachy and run the base-station launch command in
[Hardware bring-up](../docs/setup.md#4-the-real-robots). The ROS client uses the shared socket
protocol, estimates the clock offset, publishes `/image_raw` with matching `/camera_info` and
`/eye/head_yaw`, and relays `/eye/head_cmd`. Supply the measured camera YAML at the same
resolution as the bridge output. A frame with a different resolution is dropped.

The frame timestamp comes from the bridge's camera read. Clock sync corrects the machine
offset. A recorded clock is still needed to measure buffering between exposure and read.
Verify sustained frame rate, timestamp age, and the positive yaw direction on the robot.
Before starting the bridge, set the head to the desired floor-viewing pose. The bridge captures
that pose at startup and preserves its pitch, roll and position while commanding absolute pan.
Test small head turns and retained floor and anchor visibility before checking combined motion.
