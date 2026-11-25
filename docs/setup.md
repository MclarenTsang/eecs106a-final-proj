# Setup

Pick the option that matches what you have. Option 1 is enough to work on any of the maths.

## 1. No ROS (any laptop, any OS)

Needs Python 3.10 or newer.

```bash
git clone git@github.com:MclarenTsang/eecs106a-final-proj.git
cd eecs106a-final-proj
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install numpy matplotlib pytest
pytest
python tools/run_sim.py --scenario realistic --plot run.png
```

`pytest` at the repo root runs every package's tests. No install step: `conftest.py` sets the paths.
The camera tests (tag detection, calibration) skip unless OpenCV is installed: add
`pip install opencv-python pyyaml` to run them.

## 2. ROS 2 Humble (lab machines, or Ubuntu 22.04)

The repo root is the colcon workspace, as in the labs.

```bash
cd eecs106a-final-proj
rosdep install --from-paths src --ignore-src -y     # first time only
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

- TurtleBot: bring it up as in the labs, then `ros2 launch eye_bringup robot.launch.py`. This launch
  file has not been run on hardware yet. **Check first:** our unit's Pi runs Ubuntu 20.04 with no
  `/opt/ros`, plus a staff `ember-api` package in the home folder. It may not match the labs' ROS 2
  Humble setup.
- Reachy Mini: its SDK needs a newer Python than ROS 2 Humble has, so it runs in its own virtual
  environment. Start with [how_to_connect_to_reachy_robot.md](../how_to_connect_to_reachy_robot.md),
  which has a section for Windows (WSL). Then see [reachy_bridge/README.md](../reachy_bridge/README.md).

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

**Not tested yet:** ROS 2 topics and `reachy_bridge` over Tailscale. ROS 2 normally finds other
machines by multicast, which Tailscale does not carry, so expect that to need extra setup. Logging in
and running things on the robot itself works today.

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
