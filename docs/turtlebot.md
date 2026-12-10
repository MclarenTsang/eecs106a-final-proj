# TurtleBot: what runs on it, and driving it with the keyboard

Tested on the real robot on 2026-12-03, including after a power cycle. Addresses and passwords are
in the team chat, never here.

## What runs on the robot

The TurtleBot (`ember`) is a TurtleBot3 **Burger** with an LDS-02 LiDAR. Its Raspberry Pi runs
Ubuntu 20.04 with no ROS installed on the host. ROS 2 Humble runs in a Docker container:

| | |
|---|---|
| Container | `eecs106a-turtlebot3`, host network. Its start command runs `turtlebot3_bringup robot.launch.py` |
| ROS settings | `ROS_DOMAIN_ID=73`, `ROS_LOCALHOST_ONLY=1`: its topics are visible only on the robot itself |
| Workspace | `/opt/ros/humble` plus `/root/turtlebot3_ws/install` |
| Wheels | `turtlebot3_node` subscribes to `/cmd_vel` (`geometry_msgs/Twist`) |
| Installed drivers | `turtlebot3_teleop`, `teleop_twist_keyboard`, `teleop_twist_joy` |

`docker` needs `sudo`, and `sudo` needs the robot's password. Log in with `ssh ember@ember` over
Tailscale ([setup.md](setup.md#reach-both-robots-from-anywhere-tailscale)).

**After a power cycle the container is stopped.** It does not restart on boot, so after a battery
swap nothing on the robot drives until it is started again. `drive.sh` below starts it for you. By
hand it's `sudo docker start eecs106a-turtlebot3`.

## Drive it with the keyboard

There are two ways:

- **On the robot** (below): nothing needed on your laptop but SSH. Use this to move the robot
  around, to check it drives at all, or when the base station isn't set up.
- **From the base station**, through the Zenoh bridge: keyboard teleop in your ROS container, while
  the rest of the stack runs. See
  [setup.md](setup.md#turtlebot-link-its-ros-driver-to-the-base-station-zenoh) for the bridge and
  [handoff.md](handoff.md) for the teleop command used in the driving sessions. To check commands
  get through, see [Drive it from the laptop](#drive-it-from-the-laptop-over-zenoh) below.

[`tools/turtlebot/drive.sh`](../tools/turtlebot/drive.sh) runs the TurtleBot3 keyboard driver inside
the container. If the container is stopped it starts it, then waits until the wheel driver is up
(up to a minute). It is already in the robot's home folder. To put it back after a re-flash:

```bash
scp tools/turtlebot/drive.sh ember@ember:
```

Then, with the robot on the floor and room around it:

```bash
ssh -t ember@ember sudo sh drive.sh       # from a laptop; asks for the robot's password
sudo sh drive.sh                          # or, already logged in to the robot
```

| Key | What it does |
|---|---|
| `w` / `x` | forward faster / slower. Each press is a small step; past zero, `x` reverses |
| `a` / `d` | turn left / right faster, one step per press |
| `s` or space | **stop** |
| Ctrl-C | quit. It sends a stop on the way out |

The robot keeps its last speed until you change it: `w` is not hold-to-drive. Speed is capped at
the Burger's limit, about 0.22 m/s.

**One driver at a time.** The robot follows whatever command reached `/cmd_vel` last, and the Zenoh
bridge passes on commands from any base station that is connected. Close other keyboard windows
before you drive. If the stack is running on a base station, launch it with `autonomy:=false`: the
controller otherwise sends a stop every 0.05 s, even with no goal, and that fights the keyboard.

**If it fails:**

| Message | Meaning |
|---|---|
| `Error response from daemon: container ... is not running` | An older `drive.sh` that doesn't start the container. Copy the current one across (above) |
| `Could not start eecs106a-turtlebot3`, or log lines and no keys | The bringup failed. Read the log lines. The container expects the robot's control board at `/dev/ttyACM0`, so check `ls /dev/ttyACM*`, power-cycle and try again |
| `sh: 0: Can't open drive.sh` | You're not in the home folder, or the script isn't on the robot yet |

## Drive it from the laptop over Zenoh

This is what the program (the planner and controller) needs: `/cmd_vel` from the base station to
the robot. **Works**, tested on 2026-12-09 from the Windows laptop: the test below drove the robot
5.2 cm for an expected 5 cm, peak 0.062 m/s, then stopped. Earlier runs that day didn't move it at
all ([below](#if-the-robot-does-not-move)).

**1. A ROS container on the base station** (Git Bash, from a checkout of `main`). The image needs ROS
Humble plus the packages the stack uses; `eecs106a-audit-humble` on the team laptop has them. The
workspace is built inside the container, so nothing is written into the checkout:

```bash
export MSYS_NO_PATHCONV=1
docker run -d --name eye-drive --shm-size=1g -e ROS_DOMAIN_ID=106 -e ROS_LOCALHOST_ONLY=1 \
  -v "$(pwd -W):/repo:ro" eecs106a-audit-humble bash -c '
    source /opt/ros/humble/setup.bash && mkdir -p /tmp/ws/src && cp -r /repo/src/* /tmp/ws/src/ &&
    cp -r /repo/reachy_bridge /tmp/ws/src/ && cd /tmp/ws && colcon build > /tmp/build.log 2>&1;
    exec sleep infinity'
```

**2. The robot's bridge, then the base station's** with the normal config (it carries `/cmd_vel`;
the `listen_only` config used for dashboards does not):

```bash
ssh ember@ember 'bash zenoh/ember_bridge.sh'      # not restarted after a power cycle
bash tools/zenoh/base_station_bridge.sh <robot-ip> container:eye-drive
```

Other base stations may stay connected: the robot's bridge is a router, and each base station's
bridge sits in its own container network. Only one of them should send `/cmd_vel`.

**3. Check, without moving anything:**

```bash
docker exec -it eye-drive bash
source /opt/ros/humble/setup.bash
ros2 topic hz /odom                                 # about 20 Hz
ros2 daemon stop; ros2 topic info /cmd_vel         # 1 subscription, 0 publishers
python3 /repo/tools/turtlebot/cmd_vel_test.py --check
```

`ros2 topic info` asks a background daemon that keeps old entries: after a bridge restart it
showed 9 subscriptions, and 1 once the daemon was stopped. The test script counts live ones.

If the robot's bridge restarts, run `base_station_bridge.sh` again too: the old link otherwise
leaves extra `/cmd_vel` subscriptions behind.

**4. The drive test**, with someone at the robot ready to lift it. It drives 0.05 m/s for 1 s (about
5 cm), sends a second of stops, and prints how far odometry and the wheel encoders say it went:

```bash
python3 /repo/tools/turtlebot/cmd_vel_test.py
```

### If the robot does not move

On 2026-12-09 the first two runs didn't move the robot. `/cmd_vel` had a subscriber and the robot's
bridge logged the base station's publisher, but `/odom` and `/joint_states` stayed at exactly 0, as
they had since the robot booted an hour earlier. After the robot was power-cycled, its container
started with `drive.sh` (the keyboard drove it) and its bridge started again, the same test worked
first time. What was wrong before is not known; the wheels never having turned since boot points at
the robot, not the link. If it happens again, in order:

1. **Do the commands reach the robot's bridge?** Restart it with a line logged per command (no sudo):
   `ssh ember@ember 'cd ~/zenoh && RUST_LOG=info,zenoh_plugin_ros2dds::route_subscriber=trace bash ember_bridge.sh'`,
   run the test, then `ssh ember@ember 'grep -c "routing message" ~/zenoh/bridge.log'` (the working
   test logged 111). If none, the link is at fault: restart `base_station_bridge.sh`, then Docker
   Desktop (its clock, [handoff.md](handoff.md#known-problems) item 8). Restart the bridge without
   `RUST_LOG` afterwards: with the controller sending 20 commands a second the log grows fast.
2. **Does the driver get them?** On the robot, while the test runs:
   `sudo docker exec -it eecs106a-turtlebot3 bash -c '. /opt/ros/humble/setup.bash; ros2 topic echo /cmd_vel'`.
   Messages here but no motion: the driver or the motors. Try `drive.sh`; if the keyboard doesn't
   move it either, power-cycle the robot.

The whole link was also checked on the laptop with a stand-in robot (a second container running the
robot's bridge config and `ros2 topic echo /cmd_vel`): all 33 test commands arrived.

## Look at the robot's topics

Only from the robot itself, inside the container:

```bash
sudo docker exec -it eecs106a-turtlebot3 bash
. /opt/ros/humble/setup.bash && . /root/turtlebot3_ws/install/setup.bash
ros2 topic list
ros2 topic echo /odom --once
```

The variables `ROS_DOMAIN_ID=73` and `ROS_LOCALHOST_ONLY=1` are already set inside the container.
To see these topics from a base station, use the Zenoh bridge
([setup.md](setup.md#turtlebot-link-its-ros-driver-to-the-base-station-zenoh)): the base station
side uses domain 106. Like the container, the robot's bridge does not come back after a power cycle.
To only watch (so that no `/cmd_vel` can be sent), use `tools/zenoh/listen_only.json5` as the
base-station bridge config; that worked on 2026-12-09.
