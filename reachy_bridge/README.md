# reachy_bridge

Gets Reachy Mini's camera into ROS and ROS's head commands into Reachy. Owner: workstream A.

**Status: skeleton. Not yet run on the robot.**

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
python3.11 -m venv ~/reachy-venv && source ~/reachy-venv/bin/activate
pip install -r requirements.txt
python bridge.py
```

## Still to do

1. Run `bridge.py` on the robot and fix every line marked `CHECK`.
2. Write the ROS side: a node that connects to the socket, publishes `/image_raw` and `/camera_info`
   with the frame's capture time as the header stamp, and forwards `/eye/head_cmd` to the bridge.
3. Calibrate the camera (Lab 4 method) and fill in `/camera_info`.
4. Measure the capture-to-ROS delay (film a clock) and report it to workstream C.
