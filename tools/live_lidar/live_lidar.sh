#!/bin/bash
# Watch the TurtleBot's live LiDAR map in RViz. Windows with Docker Desktop (Git Bash).
#   bash tools/live_lidar/live_lidar.sh <robot-ip-or-name>     start (replaces a running one)
#   bash tools/live_lidar/live_lidar.sh stop                   stop
# Receive-only: the bridge allows no publishers, so this cannot drive the robot.
# On the robot, the ROS driver and tools/zenoh/ember_bridge.sh must be running.
set -euo pipefail

ROBOT=${1:?usage: live_lidar.sh <robot-ip-or-name> | stop}
case "$(uname -s)" in MINGW*|MSYS*) ;; *)
  echo "This script sets up the display for Docker Desktop on Windows only." >&2; exit 1 ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd -W)
REPO=$(cd "$(dirname "$0")/../.." && pwd -W)
export MSYS_NO_PATHCONV=1   # Git Bash would rewrite the container paths below

docker rm -f eye-live eye-zenoh-view > /dev/null 2>&1 || true
if [ "$ROBOT" = stop ]; then echo "stopped"; exit 0; fi

# Containers cannot look up Tailscale names, so turn a name into its address here.
if ! [[ $ROBOT =~ ^[0-9.]+$ ]] && command -v tailscale > /dev/null; then
  ROBOT=$(tailscale ip -4 "$ROBOT")
fi
docker image inspect eye-rviz:humble > /dev/null 2>&1 || docker build -t eye-rviz:humble "$HERE"

# 106 is the base station's ROS domain for the real robot (tools/zenoh/base_station_bridge.sh).
docker run -d --name eye-live --shm-size=1g -e ROS_DOMAIN_ID=106 -e ROS_LOCALHOST_ONLY=1 \
  -e DISPLAY=:0 -e WAYLAND_DISPLAY=wayland-0 -e XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir \
  -e LIBGL_ALWAYS_SOFTWARE=1 -e QT_X11_NO_MITSHM=1 -e QT_QPA_PLATFORM=xcb \
  -v /run/desktop/mnt/host/wslg/.X11-unix:/tmp/.X11-unix -v /run/desktop/mnt/host/wslg:/mnt/wslg \
  -v "$REPO:/repo:ro" eye-rviz:humble bash -c '
    mkdir -p /tmp/ws && cp -r /repo/src /tmp/ws/src && cd /tmp/ws && source /opt/ros/humble/setup.bash &&
    colcon build --packages-select eye_planning 2>&1 | tail -2 && source install/setup.bash &&
    python3 /repo/tools/live_lidar/live_view.py /repo/src/eye_bringup/rviz/eye.rviz /tmp/live.rviz &&
    (python3 /repo/tools/live_lidar/odom_pose.py > /tmp/odom_pose.log 2>&1 &) &&
    (ros2 run eye_planning planner_node --ros-args \
       --params-file /repo/src/eye_bringup/config/params.yaml -p laser_x:=-0.032 &) &&
    rviz2 -d /tmp/live.rviz' > /dev/null
docker run -d --name eye-zenoh-view --network container:eye-live \
  -e ROS_DISTRO=humble -e ROS_DOMAIN_ID=106 -e ROS_LOCALHOST_ONLY=1 \
  -v "$HERE/listen_only.json5:/listen_only.json5:ro" \
  eclipse/zenoh-bridge-ros2dds:1.10.2 -c /listen_only.json5 -e "tcp/$ROBOT:7447" > /dev/null

for _ in $(seq 20); do
  docker logs eye-zenoh-view 2>&1 | grep -q 'New ROS 2 bridge detected' && break
  sleep 1
done
if docker logs eye-zenoh-view 2>&1 | grep -q 'New ROS 2 bridge detected'; then
  echo "connected. The RViz window opens in about 15 s."
  echo "Which pose it uses: docker exec eye-live cat /tmp/odom_pose.log"
else
  echo "no bridge answered on port 7447 after 20 s. Is ember_bridge.sh running on the robot?" >&2
  docker rm -f eye-live eye-zenoh-view > /dev/null 2>&1 || true
  exit 1
fi
