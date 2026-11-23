# reachy_bridge

Gets Reachy Mini's camera into ROS and ROS's head commands into Reachy. Owner: workstream A.

**Status: skeleton.** Tested against the robot from a Windows laptop on 2026-11-22 (robot daemon
1.3.0, SDK 1.3.0): connecting by IP and reading the head pose work. **Camera frames do not work yet
from Windows** (see Camera below). Head commands have not been tried.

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
| `bridge.py` | SDK side: sends JPEG frames with capture time and head yaw, obeys head commands. Untested. |
| `requirements.txt` | For the bridge's own virtual environment. |

## Run

```bash
python3.12 -m venv ~/reachy-venv && source ~/reachy-venv/bin/activate   # Windows: py -3.12 -m venv, then ~\reachy-venv\Scripts\activate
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

On a laptop (not the robot), the SDK streams the camera over WebRTC. In SDK 1.3.0 that needs the
`reachy-mini[gstreamer]` extra, which needs PyGObject 3.42–3.46: hard to install on Windows, easy on
Linux. Without it, `ReachyMini()` fails with `No module named 'gst_signalling'` and the process hangs
instead of exiting. Ways forward:

- Update the robot. Newer SDKs ship GStreamer as Windows wheels.
- Run `bridge.py` on Linux (WSL Ubuntu, or a lab machine).
- Run `bridge.py` on the robot itself, which reads the camera locally without WebRTC.

## Still to do

1. Run `bridge.py` on the robot and fix every line marked `CHECK`.
2. Write the ROS side: a node that connects to the socket, publishes `/image_raw` and `/camera_info`
   with the frame's capture time as the header stamp, and forwards `/eye/head_cmd` to the bridge.
3. Calibrate the camera (Lab 4 method) and fill in `/camera_info`.
4. Measure the capture-to-ROS delay (film a clock) and report it to workstream C.
