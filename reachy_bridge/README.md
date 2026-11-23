# reachy_bridge

Gets Reachy Mini's camera into ROS and ROS's head commands into Reachy. Owner: workstream A.

**Status: skeleton.** Tested against the robot from a Windows laptop on 2026-11-22 (robot daemon
1.3.0, SDK 1.3.0): connecting by IP and reading the head pose work. Running `bridge.py` on the robot
and viewing with `view_camera.py` is the team's camera setup
([how_to_connect_to_reachy_robot.md](../how_to_connect_to_reachy_robot.md)). That hasn't been run end
to end yet. Head commands have not been tried.

## Why it is not a ROS package

ROS 2 Humble runs on Python 3.10. The Reachy Mini SDK needs a newer Python. So the SDK lives in its
own process and talks to ROS over a local TCP socket. `COLCON_IGNORE` keeps colcon out of this folder.

```
Reachy Mini SDK  <->  bridge.py (Python 3.11+)  <== TCP 8106 ==>  ROS node (Python 3.10)  <->  topics
```

## Files

| File | What it is |
|---|---|
| `protocol.py` | The wire format. Standard library only, so both sides import the same file. Tested. |
| `bridge.py` | SDK side: sends a JPEG frame with time and head yaw each time the client asks (`next_frame`). Camera tested on the robot. Head commands untested. |
| `view_camera.py` | Laptop side, for testing: shows the frames the bridge sends. Takes the robot's IP. |
| `requirements.txt` | For the bridge's own virtual environment. |

## Run

**On the robot (the team's setup).** The robot reads its camera locally, so nothing extra is needed.
Full steps, including Windows/WSL, are in [how_to_connect_to_reachy_robot.md](../how_to_connect_to_reachy_robot.md):

```bash
scp reachy_bridge/bridge.py reachy_bridge/protocol.py pollen@<robot-ip>:~/
ssh pollen@<robot-ip> python bridge.py                  # no --reachy-ip: uses the local daemon
python reachy_bridge/view_camera.py <robot-ip>          # on your laptop, to check frames arrive
```

**On a laptop.** Connecting and head commands work anywhere, including plain Windows. Receiving the
camera on a laptop needs extra GStreamer setup; see [Camera](#camera).

```bash
python3.12 -m venv ~/reachy-venv && source ~/reachy-venv/bin/activate
pip install -r requirements.txt
python bridge.py --reachy-ip <robot-ip>        # or set REACHY_IP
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
same WSL reaches the bridge at `localhost:8106`. The TurtleBot is different: ROS 2 discovery from WSL
will need mirrored networking. That isn't written up or tested yet.

If the robot is updated past 1.3.0, redo step 2 with the new pin. Step 3 may then be unnecessary,
since newer SDKs bring their own GStreamer.

**Asking for frames.** The bridge only sends a frame after the client sends `next_frame`. Without
this, frames queued up on the Wi-Fi and arrived 1-2 s late. An old `view_camera.py` gets nothing from
the new bridge, so update both together.

## Still to do

1. Run `bridge.py` on the robot and fix every line marked `CHECK`.
2. ROS side: `eye_bringup/camera_bridge_node` publishes `/image_raw` (tested 2026-11-22 with the
   real camera: ~10 frames/s, ~0.1 s old). Still needs `/camera_info` and forwarding `/eye/head_cmd`.
   The stamp is taken just before `get_frame()` on Reachy, not the true capture time.
3. Calibrate the camera (Lab 4 method) and fill in `/camera_info`.
4. Measure the capture-to-ROS delay (film a clock) and report it to workstream C.
