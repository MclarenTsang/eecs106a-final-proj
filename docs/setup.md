# Setup

Pick the option that matches what you have. Option 1 is enough to work on any of the maths.

## 1. No ROS (any laptop, any OS)

Needs Python 3.10 or newer.

```bash
git clone git@github.com:MclarenTsang/eecs106a-final-proj.git
cd eecs106a-final-proj
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install numpy matplotlib pytest opencv-contrib-python pyyaml
python -m pytest
python tools/run_sim.py --scenario realistic --plot run.png
```

`pytest` at the repo root runs every package's tests. No install step: `conftest.py` sets the paths.
OpenCV and PyYAML enable the perception and configuration tests. The GitHub Actions workflow builds the workspace and checks the ROS 2 Humble simulator topics.

## 2. ROS 2 Humble (lab machines, or Ubuntu 22.04)

The repo root is the colcon workspace, as in the labs.

```bash
cd eecs106a-final-proj
rosdep install --from-paths src reachy_bridge --ignore-src -y     # first time only
colcon build --symlink-install
source install/setup.bash
ros2 launch eye_bringup sim.launch.py
```

`--symlink-install` means Python edits take effect without rebuilding. Rebuild after adding a file,
an entry point or a launch file.

Run one node on its own, as in the labs:

```bash
ros2 run eye_control controller_node --ros-args -p controller:=feedback_lin
```

## 3. ROS 2 in Docker (Windows or Mac, no ROS install)

```bash
docker run -it --rm -v "${PWD}:/ws" -w /ws ros:humble-ros-base bash
# inside the container:
colcon build && source install/setup.bash
pytest
ros2 launch eye_bringup sim.launch.py
```

The image already has numpy, pytest and tf2. It does not have OpenCV: run the `rosdep install` line
from option 2 before working on perception. No RViz this way. Use it to check that your node builds
and talks to the others.

Known problem: on Docker Desktop for Windows, ROS timers can fire late, because the virtual
machine's clocks disagree. The simulator catches up, but a run can look jerky. It is the machine,
not the code.

## 4. The real robots

Hardware lives at Sam's place. Login details and addresses are shared in the team chat, **never in
this repo**.

**Quick demo, no ROS:** Reachy can follow the TurtleBot by its tags on its own. See
[Follow the TurtleBot's tags](../reachy_bridge/README.md#follow-the-turtlebots-tags).

### Bring-up and evaluation plan

1. **Identify and connect the TurtleBot.** The supplied Pi is documented as Ubuntu 20.04 with a staff
   `ember-api` package and no system ROS 2 installation. With the robot online, check the staff
   package's drive, odometry and LiDAR interfaces and confirm the model with course staff. Use the
   supported driver or build a bridge for that API. Before autonomous motion, verify that the driver
   accepts `/cmd_vel`, publishes `/odom`, `/scan` and TF with the documented frames, and stops within
   0.5 s if commands go away. Record the measured limits and sensor geometry below.
2. **Prepare Reachy and the arena.** Start the TCP bridge using the SDK environment described in
   [reachy_bridge/README.md](../reachy_bridge/README.md). Print and measure the checkerboard and tags,
   use the deployment stream mode with focus locked, and save the measured intrinsics and tag
   transforms as `camera.yaml` and `tags.yaml`. Verify the timestamps and tape-measure checks before
   sending a goal.
3. **Drive the fixed-camera Floor course.** With the TurtleBot driver and the Reachy TCP server
   running, launch from the base station. The tracker is disabled by default and first-drive cruise
   speed is 0.08 m/s.

   ```bash
   ros2 launch eye_bringup robot.launch.py reachy_host:=reachy-mini \
     camera_file:=/path/to/camera.yaml tags_file:=/path/to/tags.yaml rviz:=true
   ```

   Both paths are required with Reachy. With an external calibrated `/camera_info` publisher,
   omit `reachy_host` and `camera_file`, but still provide the measured `tags_file`. The files
   checked into `src/eye_perception/config` contain placeholder values for synthetic bench tests;
   select them explicitly only for those tests.

   Verify `/image_raw`, `/camera_info`, `/eye/robot_fix`, `/eye/obstacle_grid`, `/odom`, `/scan` and
   `/state`. Check `/state` at a taped checkpoint and confirm motion stops when either the pose or
   LiDAR stream drops out. Start with a supervised short goal. Record the runs and a clean video,
   then collect 10 trials on each of two layouts. The acceptance target is 8/10 per layout within
   10 cm with no collision.
4. **Enable the Realistic features.** Set `head_tracker:=true arena_width:=3.0 arena_height:=2.0`
   for a measured 3 m by 2 m arena. Supply `reachy_pivot:=x,y` in world coordinates to enable the
   short yaw-based fallback when anchors leave view. Supply `floor_reference:=/path/to/floor.png`
   with a crop of unobstructed floor under test lighting to enable tag-free segmentation. Test
   `require_lidar_clearance:=true` to route through observed free space and advance in stages
   toward the edge of observations. It is opt-in for hardware commissioning.
5. **Measure and report.** Record synchronized bags, tune from measured speeds and scan geometry,
   confirm clicked goals in RViz, and run the 1, 2 and 4 s occlusion tests and the moved-box test.
   Record 10 runs on each of three layouts with a 9/10 target and report checkpoint error. Use
   `python tools/height_sweep.py` for the simulated baseline and repeat at measured camera heights.
   Run `python tools/replay.py run.npz --ekf-inputs full`, then with `odom` and `camera`, to compare
   estimates on the same recorded trajectory. Add `--checkpoints checkpoints.csv` to score measured
   checkpoints with columns `t,x,y` (seconds from the first recorded message, metres in world).
   The optional voice tier follows Realistic acceptance.

### Reach both robots from anywhere (Tailscale)

Tested on 2026-11-22. Both robots and Mclaren's laptop are on one Tailscale network, so you can log
in to them from home as long as they are switched on. The robots' names on it are `ember` (TurtleBot)
and `reachy-mini` (Reachy).

**Join (each teammate, once).**

1. Ask Mclaren for an invite, and accept it with the account you want to use.
2. Install [Tailscale](https://tailscale.com/download) on your laptop and sign in with that account.
3. Tell Mclaren. New devices wait for approval before they can see anything.
4. Check, then log in:

```bash
tailscale status                  # ember and reachy-mini should be listed
tailscale ping ember
ssh ember@ember                   # TurtleBot
ssh pollen@reachy-mini            # Reachy
```

Reachy's dashboard is at `http://reachy-mini:8000`. Anywhere this repo asks for `<robot-ip>`, use the
robot's Tailscale name or the `100.x.x.x` address from `tailscale status`.

**If a robot does not answer.** It is off, still starting, or not on Wi-Fi. Reachy takes a minute or
two after power-on. Its robot port (7447) only opens once its daemon is running: start it from the
dashboard.

**Put a robot on Tailscale (already done for both; for a re-flashed card).** From a laptop on the
same Wi-Fi as the robot:

```bash
ssh -t <user>@<robot-ip> "curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up"
```

It asks for the robot's password, installs Tailscale (slow on Reachy: 10 to 20 minutes), then prints
a login link. Open the link and sign in with the account that owns the network. If it then says
"To approve your machine", approve it on the Machines page of the Tailscale admin console.

ROS 2 normally finds other machines by multicast, which Tailscale does not carry. The TurtleBot's
topics cross it through the Zenoh bridge described
[below](#turtlebot-link-its-ros-driver-to-the-base-station-zenoh). **Not tested yet:**
`reachy_bridge` over Tailscale. Logging in and running things on the robot itself works today.

### TurtleBot: get it on Wi-Fi and log in

Tested on 2026-11-22 from a Windows 11 laptop. The robot's computer is a Raspberry Pi 4 Model B
running Ubuntu 20.04, login user `ember`. Its network settings live in
`/etc/netplan/50-cloud-init.yaml` on the SD card's Linux partition.

**Log in once it's on the network.** Find its address in the router's device list (a Raspberry Pi
network ID starts `D8:3A:DD`, `DC:A6:32`, `E4:5F:01` or `B8:27:EB`), then:

```bash
ssh ember@<robot-ip>
```

Reserve that address in the router so it stays the same.

**Change its Wi-Fi.** Log in, then edit the settings file:

```bash
sudo nano /etc/netplan/50-cloud-init.yaml
sudo netplan try        # applies it, rolls back after 120 s unless you press Enter
```

Use this layout. Indent with **spaces only**: a single tab makes netplan reject the whole file, and
then not even Ethernet comes up. Keep the `ethernets` block, so a cable always works as a way back in.

```yaml
network:
    version: 2
    ethernets:
        eth0:
            dhcp4: true
            dhcp6: true
            optional: true
    wifis:
        wlan0:
            renderer: networkd
            dhcp4: true
            optional: true
            access-points:
                "<wifi-name>":
                    password: "<wifi-password>"
```

You can list several networks under `access-points`.

**No Wi-Fi and no monitor: use an Ethernet cable to your laptop.** A direct cable has no router to
hand out addresses, but both ends give themselves an IPv6 link-local address, so nothing needs
setting up. Plug in, power the robot on, wait a minute, then in PowerShell:

```powershell
Get-NetAdapter                                   # note the ifIndex of your Ethernet port, e.g. 4
ping -6 -n 3 "ff02::1%4"                         # wake up everything on the cable
Get-NetNeighbor -InterfaceIndex 4 -AddressFamily IPv6 | Where-Object IPAddress -like 'fe80*'
ssh ember@fe80::xxxx:xxxx:xxxx:xxxx%4            # the fe80 address from the line above
```

If the laptop shows `ReceivedBytes` of 0 in `Get-NetAdapterStatistics -Name Ethernet` after a few
minutes, the Pi isn't sending anything: see the troubleshooting list below.

**Can't log in at all: edit the SD card from Windows.** The settings file is on an ext4 partition,
which Windows can't read, so pass the card reader through to WSL with
[usbipd-win](https://github.com/dorssel/usbipd-win). `wsl --mount` failed on our USB card reader
with error `0x8007000f`.

```powershell
usbipd list                                      # find the card reader's BUSID, e.g. 3-1
usbipd bind --busid 3-1                          # admin PowerShell, first time only
usbipd attach --wsl --busid 3-1
```

```bash
# inside WSL
lsblk                                            # the card shows up as sdX: sdX1 system-boot, sdX2 writable
sudo mkdir -p /mnt/pi && sudo mount /dev/sdX2 /mnt/pi
sudo cp /mnt/pi/etc/netplan/50-cloud-init.yaml /mnt/pi/etc/netplan/50-cloud-init.yaml.orig
sudo nano /mnt/pi/etc/netplan/50-cloud-init.yaml
grep -P '\t' /mnt/pi/etc/netplan/50-cloud-init.yaml && echo "TABS - fix before booting"
sudo umount /mnt/pi
```

```powershell
usbipd detach --busid 3-1
```

Don't bother editing `network-config` or `user-data` on the `system-boot` partition (the one Windows
can open). cloud-init only reads them on the very first boot, and this card has booted many times.

**Troubleshooting by the Pi's LEDs** (the two tiny ones by its power port, not the Ethernet jack):

| What you see | Meaning | Fix |
|---|---|---|
| Red on, green flickers, then goes quiet | Booted normally | If it still isn't on the network, the netplan file is wrong. Check for tabs. |
| Red on for a moment, then off | Not enough power | Charge the battery, or power the Pi from a 5 V / 3 A USB-C charger to test. |
| Red on, green never lights | The Pi 4's built-in bootloader is corrupt | Run the bootloader recovery below. |

Bootloader recovery: with a spare card, use Raspberry Pi Imager → Misc utility images → Bootloader
(Pi 4 family) → SD Card Boot. Without one, copy `RECOVERY.BIN`, `PIEEPROM.BIN`, `PIEEPROM.SIG`,
`VL805.BIN` and `VL805.SIG` from the official `rpi-boot-eeprom-recovery-*-2711-*-sd` release of
[rpi-eeprom](https://github.com/raspberrypi/rpi-eeprom/releases) onto the robot card's `system-boot`
partition. That release ships as a disk image, so take those files out of its FAT partition; never
write the image itself to the robot's card, which would wipe it. Boot once, and the green LED
blinks rapidly when it's done. Then put the card back in the laptop and delete or rename
`RECOVERY.BIN`, or the Pi repeats the recovery on every boot.

### TurtleBot: link its ROS driver to the base station (Zenoh)

Tested on 2026-12-03 from a Windows 11 laptop running ROS in Docker Desktop, on the home Wi-Fi and
over Tailscale. The TurtleBot's driver runs on the robot with `ROS_DOMAIN_ID=73` and
`ROS_LOCALHOST_ONLY=1`, so its topics never leave the robot on their own. Plain ROS discovery also
cannot cross Docker Desktop, WSL or Tailscale. A [Zenoh bridge](https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds)
on each side carries the topics over one TCP connection that the base station opens to the robot's
port 7447.

Only these topics cross, set in `tools/zenoh/*.json5`: `/scan`, `/odom`, `/imu`, `/tf`, `/tf_static`,
`/battery_state` and `/joint_states` from the robot, and `/cmd_vel` to it. Camera images stay on the
base station.

**On the robot** (once the driver is running; no sudo needed). The first run downloads the bridge
(10 MB) and checks its checksum:

```bash
scp -r tools/zenoh ember@<robot-ip>:
ssh ember@<robot-ip> 'bash zenoh/ember_bridge.sh'        # add "stop" to stop it
```

It prints one route per driver topic. If it prints none, the driver is not running. The bridge does
not survive a reboot: run the second line again. To stop it:
`ssh ember@<robot-ip> 'bash zenoh/ember_bridge.sh stop'`.

**On the base station** (needs Docker). Use the robot's address, or `ember` over Tailscale. If ROS
is installed on the Ubuntu machine itself:

```bash
bash tools/zenoh/base_station_bridge.sh <robot-ip>
```

If ROS runs in a container (Docker Desktop on Windows or Mac), start that container first with a
name and the domain, then give the script the name. On Windows, run the script in Git Bash: `bash`
in PowerShell is WSL, which has no Docker by default.

```bash
docker run -it --name <ros-container> -e ROS_DOMAIN_ID=106 <your usual options and image>
bash tools/zenoh/base_station_bridge.sh <robot-ip> container:<ros-container>
```

Only the container form has been run so far. The bridge joins that container's network, so run the
script again whenever you restart the ROS container. Stop the bridge with `docker rm -f eye-zenoh`.

Run the stack with `ROS_DOMAIN_ID=106` on the base station. The robot's side stays on 73. The
numbers differ on purpose: the simulator rehearsal in [demo-audit.md](demo-audit.md) uses domain 73
on the base station, and a simulated controller must never reach the real `/cmd_vel`.

If the robot's bridge restarts, the base station's reconnects by itself within a few seconds.
`/cmd_vel` then shows two subscriptions until you run the base-station script again.

**Check it**, from the base station's ROS shell. Nothing here moves the robot:

```bash
ros2 topic hz /scan          # about 9 Hz
ros2 topic hz /odom          # about 19 Hz
ros2 topic info /cmd_vel     # Subscription count: 1
```

Measured through the bridge with the robot parked: `/scan` 9.2 Hz, `/odom` 18.8 Hz, `/imu` 19 Hz,
`/tf` 30 Hz, and the laser, IMU and base frames in `/tf_static`. No `/cmd_vel` message has been sent
through it yet: that waits for the first drive test.

**Who can drive the robot.** The robot's bridge listens on every network the robot is on and asks
for no password. While it runs, any machine on the same Wi-Fi or on our Tailscale network can send
`/cmd_vel`, including a second teammate's base station. So:

- Only one base station connects at a time.
- Stop the base station's bridge before you run the simulator or the tests on that machine.
- Stop the robot's bridge when the robot is unattended with the motors powered.

Known problem: on Mclaren's laptop the Linux virtual machine that Docker Desktop and WSL share keeps
time badly. Its clock ran 6 % fast and was pulled back by about 1.7 s every 25 s, while the laptop's
own clock and both robots' clocks stayed steady. Message stamps from the robot therefore looked
between 0 and 1.7 s old, which is enough to trip the stack's freshness checks. Measure it before a
run: compare `date +%s.%N` in the container and on the robot a few times over a minute.

## 5. Measured numbers

The simulator and the controller start from spec-sheet guesses. Replace each with a measurement once
we have one (issues E2 and E4). `pytest` checks that this table and the code agree: put a number in
**Measured** only after you have copied it into the code, and keep **In the code** up to date.

How to measure: record a bag during a run (see [simulator.md](simulator.md), "Replay"), convert it
with `tools/bag_to_recording.py`, then run `python tools/fit_params.py run.npz`. For the speed and
turn limits, drive flat out for a few seconds and spin in place at full rate during the recording.
Leave the robot still for a few seconds too, for the LiDAR noise.

| Quantity | Unit | Code | In the code | Measured | How |
|---|---|---|---|---|---|
| TurtleBot top speed | m/s | `RobotParams.v_max` | 0.22 | not yet | `fit_params.py`, full-speed drive (A1) |
| TurtleBot top turn rate | rad/s | `RobotParams.w_max` | 2.84 | not yet | `fit_params.py`, spin in place (A1) |
| TurtleBot acceleration | m/s² | `RobotParams.a_max` | 1.0 | not yet | `fit_params.py` |
| TurtleBot turn acceleration | rad/s² | `RobotParams.alpha_max` | 6.0 | not yet | `fit_params.py` |
| TurtleBot footprint radius | m | `RobotParams.radius` | 0.105 | not yet | tape measure; also `planner_node.robot_radius` |
| Base stops after no command for | s | `RobotParams.cmd_timeout` | 0.5 | not yet | stop publishing, time it |
| Odometry distance scale error | | `RobotParams.odom_scale_d` | 0.01 | not yet | drive 2 m along a tape, compare `/odom` |
| Odometry turn scale error | | `RobotParams.odom_scale_th` | 0.02 | not yet | spin 10 turns, compare `/odom` |
| Odometry rate | Hz | `SimConfig.odom_rate` | 30 | not yet | `fit_params.py` |
| LiDAR beams per scan | | `LidarParams.n_beams` | 360 | not yet | `fit_params.py` |
| LiDAR rate | Hz | `LidarParams.rate` | 5.0 | not yet | `fit_params.py` |
| LiDAR closest range | m | `LidarParams.range_min` | 0.12 | not yet | `/scan` `range_min` |
| LiDAR farthest range | m | `LidarParams.range_max` | 3.5 | not yet | `/scan` `range_max` |
| LiDAR range noise | m | `LidarParams.noise` | 0.01 | not yet | `fit_params.py`, robot still |
| Controller speed limit | m/s | `Limits.v_max` | 0.2 | not yet | about 90 % of the top speed; also `params.yaml` |
| Controller turn limit | rad/s | `Limits.w_max` | 2.0 | not yet | about 70 % of the top turn rate; also `params.yaml` |
| Controller acceleration limit | m/s² | `Limits.a_max` | 0.8 | not yet | below the measured acceleration; also `params.yaml` |
| Controller turn acceleration limit | rad/s² | `Limits.alpha_max` | 5.0 | not yet | below the measured value; also `params.yaml` |
| Camera horizontal field of view | deg | `EyeParams.hfov` | 75 | not yet | calibration (B1) |
| Camera focal length | px | `EyeParams.focal_px` | 828 | not yet | calibration (B1) |
| Camera height above floor | m | `EyeParams.height` | 0.75 | not yet | tape measure, per setup |
| Fixes per second | Hz | `EyeParams.rate` | 15 | not yet | `fit_params.py`, once perception runs (B2) |
| Fix delay, capture to arrival | s | `EyeParams.delay` | 0.15 | not yet | video delay measurement (C) |
| Fix delay jitter | s | `EyeParams.delay_jitter` | 0.03 | not yet | `fit_params.py` |
| Frames with no fix while in view | | `EyeParams.dropout` | 0.05 | not yet | count over a still recording (B2) |
| Image error of a tag corner | px | `EyeParams.pixel_noise` | 1.5 | not yet | spread of fixes on a still robot (B4) |
| Head turn rate | deg/s | `EyeParams.pan_rate` | 90 | not yet | time a large head command (A2) |
| Head and body pan limit | deg | `EyeParams.pan_limit` | 155 | not yet | Reachy SDK limits (A2) |

## Add a node

1. Put the maths in a plain Python file in your package and test it with pytest.
2. Wrap it in a node file. Copy `ekf_node.py` or `planner_node.py` for the pattern. Test the
   node's callbacks without ROS using the fake rclpy in `tests/fake_ros.py`; see
   `tests/test_planner_node.py`.
3. Add the entry point to the package's `setup.py`.
4. Add it to a launch file in `eye_bringup`.
5. If it publishes or reads a new topic, add it to [interfaces.md](interfaces.md) and tell the team.
