#!/bin/bash
# Run on the base station. Starts the Zenoh bridge that connects out to the TurtleBot's bridge.
#   bash tools/zenoh/base_station_bridge.sh <robot-ip-or-name> [docker-network]
# docker-network is "host" by default, for ROS installed on this Ubuntu machine. When ROS runs
# in a container (Docker Desktop on Windows or Mac), pass container:<that container's name>.
# Stop it with: docker rm -f eye-zenoh
set -euo pipefail

# The base station's ROS domain for the real robot. Run the stack with ROS_DOMAIN_ID=106.
# It differs from the simulator rehearsal's domain on purpose: a simulated controller
# must never reach the real /cmd_vel.
DOMAIN=106

ROBOT=${1:?usage: base_station_bridge.sh <robot-ip-or-name> [docker-network]}
NETWORK=${2:-host}
case "$(uname -s)" in MINGW*|MSYS*)
  if [ "$NETWORK" = host ]; then
    echo "On Windows, pass container:<name of your ROS container> as the second argument." >&2
    exit 1
  fi ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd)
# Git Bash's own paths (/c/..., or /tmp/... for the temp folder) are not always paths Docker
# Desktop can mount; pwd -W gives the Windows form (C:/...), which always is.
case "$(uname -s)" in MINGW*|MSYS*) HERE=$(cd "$(dirname "$0")" && pwd -W) ;; esac
export MSYS_NO_PATHCONV=1   # Git Bash on Windows would rewrite the container paths below

docker rm -f eye-zenoh > /dev/null 2>&1 || true
docker run -d --rm --name eye-zenoh --network "$NETWORK" \
  -e ROS_DISTRO=humble -e ROS_DOMAIN_ID=$DOMAIN -e ROS_LOCALHOST_ONLY=1 \
  -v "$HERE/base_station.json5:/base_station.json5:ro" \
  eclipse/zenoh-bridge-ros2dds:1.10.2 -c /base_station.json5 -e "tcp/$ROBOT:7447" > /dev/null
for _ in $(seq 15); do
  docker logs eye-zenoh 2>&1 | grep -q 'New ROS 2 bridge detected' && break
  sleep 1
done
if docker logs eye-zenoh 2>&1 | grep -q 'New ROS 2 bridge detected'; then
  echo "connected to the bridge on $ROBOT (container eye-zenoh, ROS domain $DOMAIN)"
else
  echo "no bridge answered at $ROBOT:7447 after 15 s. Is ember_bridge.sh running on the robot?" >&2
  docker logs eye-zenoh 2>&1 | grep -E 'WARN|ERROR' | tail -3 >&2 || true
  docker rm -f eye-zenoh > /dev/null 2>&1 || true   # do not leave it retrying in the background
  exit 1
fi
