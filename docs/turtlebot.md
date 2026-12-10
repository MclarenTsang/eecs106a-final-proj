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
  [handoff.md](handoff.md) for the teleop command used in the driving sessions.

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

## Watch the live LiDAR map (Windows, Docker Desktop)

[`tools/live_lidar/live_lidar.sh`](../tools/live_lidar/live_lidar.sh) opens RViz on a laptop with
the map the planner builds from the robot's `/scan`. It needs no camera and no base-station stack.
Tested on 2026-12-09 with the robot standing still.

```bash
bash tools/live_lidar/live_lidar.sh ember     # Git Bash, with Tailscale and Docker Desktop running
bash tools/live_lidar/live_lidar.sh stop
```

On the robot, the driver container and `ember_bridge.sh` must be running. The first run builds a
Docker image with RViz, which takes a few minutes. The window can open minimised: look for RViz in
the taskbar.

- **It cannot drive the robot.** Its Zenoh bridge ([`listen_only.json5`](../tools/live_lidar/listen_only.json5))
  allows no publishers, and it starts no controller.
- **The pose is not the real one.** With `/odom` it follows odometry from where the robot was at
  start-up, so the map drifts as the robot drives (not tried on the robot yet). With no `/odom`
  for 4 s (the wheel driver is down) it takes the robot as standing still, and the map smears if
  the robot is moved. `docker exec eye-live cat /tmp/odom_pose.log` says which one it chose.
- **The map is 6 m square,** centred on the robot's starting point, not the arena.
- For the map in arena coordinates, run the full stack with `rviz:=true` instead: the **LiDAR map**
  display is in the standard RViz layout.

The bridge logs `Error treating timestamp` when the robot's clock is ahead of the laptop's. The
data still arrives.
