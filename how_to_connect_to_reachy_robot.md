# Reachy Mini setup

We connected the Reachy Mini to Sam’s Mac over Wi-Fi using
the Reachy Mini Control desktop app (you need the most updated version to the applestore app won't work)

## How we connected

1. Turned on Reachy Mini.
2. Open the Desktop App and Connect to Hugging Face when prompted
3. Created a Hugging Face account
4. Downloaded and opened the Reachy Mini Control desktop app.
   During setup, we saw a message about outdated software that
   directed us to use the desktop app.
5. Connected Reachy to the workspace Wi-Fi.
6. Connected the laptop to the same Wi-Fi.
7. Selected Reachy in the app and connected to it.

## What we verified

- The app detected Reachy over Wi-Fi.
- The robot’s status showed “Ready.”
- The live camera preview worked on the laptop.

At that point, the app displayed these versions:

- Reachy Mini Control: v0.9.38
- Robot daemon: v1.3.0

These are the versions we observed during setup.

## Project code setup

Our project code lives in this team repository.
Reachy’s Coding Lab application is optional.

The Mac has Python 3.11.0 installed. To prepare the bridge
environment, run these commands from the repository root:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r reachy_bridge/requirements.txt

Check the imports with:

    python -c "import cv2; import numpy; from reachy_mini import ReachyMini; print('Imports worked!')"

Each time a new terminal is opened, activate the environment:

    source .venv/bin/activate

## Current status and next steps

The camera works through the desktop app. Camera access from
our Python code and the connection to ROS still need testing.

The current bridge.py waits for a ROS client to connect before
it starts sending camera frames.

---SSH into Reachy---
1. make sure you're in venv
2. How to SSH:
    ssh Username: ssh pollen@reachy-mini.local
    Default Password: root
3. Paste this into the SSH terminal to verify the camera works:
python - <<'PY'
import time
from reachy_mini import ReachyMini

with ReachyMini() as mini:
    print("Connected. Waiting for a camera frame...")
    deadline = time.monotonic() + 15

    while time.monotonic() < deadline:
        frame = mini.media.get_frame()

        if frame is not None:
            print("Camera frame received!")
            print("Image shape:", frame.shape)
            break

        time.sleep(0.1)
    else:
        print("No camera frame received within 15 seconds.")
PY
4. Reachy should return a confirmation that it received the camera frame, should list an image shape, ex(720, 1280, 3)

Note: on the robot, plain `python` is the system Python, which has no SDK or OpenCV. If you get
`No module named 'reachy_mini'` or `'cv2'`, run `source /venvs/apps_venv/bin/activate` on the robot
first. That venv has reachy-mini 1.3.0 and OpenCV (checked 2026-11-22).

## Windows: use WSL

Some of us use Windows. Do the same steps inside Ubuntu on WSL 2. Two differences:

- Windows and WSL can't resolve `reachy-mini.local`, so use the robot's IP everywhere instead. Get it
  from the team chat, the router's device list, or Reachy Mini Control.
- Ubuntu 24.04 has Python 3.12, not 3.11. That's fine: the SDK supports Python 3.10 and newer.

All four steps were tested in WSL on 2026-11-22 against the robot (daemon 1.3.0): the camera window
opened on the Windows desktop.

**1. Ubuntu.** If you don't have it, run this in PowerShell, then open "Ubuntu" from the Start menu:

    wsl --install -d Ubuntu-24.04

**2. The project code.** Inside Ubuntu, clone into your Linux home rather than under `/mnt/c`. It's
much faster there, and it keeps this Linux `.venv` away from any Windows one.

    sudo apt update && sudo apt install -y python3-venv git
    git clone https://github.com/MclarenTsang/eecs106a-final-proj.git ~/eecs106a-final-proj
    cd ~/eecs106a-final-proj
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r reachy_bridge/requirements.txt
    python -c "import cv2; import numpy; from reachy_mini import ReachyMini; print('Imports worked!')"

**3. SSH into Reachy** by IP. The password and the camera check are the same as above:

    ssh pollen@<robot-ip>

**4. See the camera on your laptop.** Copy the bridge onto the robot and start it there with the
robot's SDK Python (plain `python` fails with `No module named 'cv2'`):

    ssh pollen@<robot-ip> 'mkdir -p ~/eye-deploy'
    scp -r reachy_bridge pollen@<robot-ip>:~/eye-deploy/
    ssh -t pollen@<robot-ip> 'cd ~/eye-deploy/reachy_bridge && /venvs/apps_venv/bin/python bridge.py'

Set the head to the desired floor-viewing pose before starting the bridge. It captures that
pose at startup and preserves its pitch and roll during pan commands. Verify floor and anchor
visibility with small turns before using active tracking.

Keep the `-t`. Without it, Ctrl-C closes SSH but leaves `bridge.py` running on the robot. The next
start then fails with `Address already in use`. If you see that error, a bridge is already running:
connect to it, or stop it with `ssh pollen@<robot-ip> pkill -f bridge.py`.

Leave that running. In a second Ubuntu terminal (`cd ~/eecs106a-final-proj && source .venv/bin/activate`):

    python reachy_bridge/view_camera.py <robot-ip>

The window opens on your Windows desktop through WSLg, which is built into Windows 11. Press q to
quit. The bridge serves one viewer at a time, so a second one waits until the first quits.

Measured from WSL on 2026-11-22: 1280×720 JPEG frames of about 96 KiB at about **4 frames per
second**. Also, **the robot's clock was about 7.5 s behind the laptop's**. Frame timestamps come from
the robot's clock.

Both have fixes waiting to be tried on the robot (2026-11-25). The bridge now prints where its time
goes every 5 s, and `view_camera.py` prints the frame rate, the robot's clock offset and each frame's
true age. Copy `pipeline.py` across with the other two files, as above. What to do with the numbers
is in [reachy_bridge/README.md](reachy_bridge/README.md#frame-rate-and-clock).

WSL's default networking reaches the robot with no extra setup. The TurtleBot is different:
ROS 2 discovery from WSL will need mirrored networking (`networkingMode=mirrored` under `[wsl2]` in
`%UserProfile%\.wslconfig`). That isn't written up or tested yet.

Next steps:

1. Verify the Python installation and imports.
2. Test receiving Reachy’s camera images in Python
3. Connect the bridge to the ROS side.
4. Use the images to detect TurtleBot and obstacles.

Keep Wi-Fi passwords and device addresses in the team chat.
