#!/bin/bash
# Run on the TurtleBot as the normal user (no sudo needed), from the folder this file is in.
# Installs the Zenoh bridge on the first run, then starts it next to the ROS driver.
#   bash ember_bridge.sh         install if needed, then (re)start
#   bash ember_bridge.sh stop    stop it
set -euo pipefail

VERSION=1.10.2
ZIP=zenoh-plugin-ros2dds-$VERSION-aarch64-unknown-linux-gnu-standalone.zip
SHA256=af4ee9ee4b442a88dcff9051c56ff853025efbaf6ffb8405f7bc24a761b7b9da
HERE=$(cd "$(dirname "$0")" && pwd)
BRIDGE=$HERE/zenoh-bridge-ros2dds

# Process names are cut to 15 characters. This matches a bridge started from any folder.
running() { pgrep -x zenoh-bridge-ro > /dev/null; }

if running; then
  pkill -x zenoh-bridge-ro || true
  for _ in $(seq 10); do running || break; sleep 0.5; done
  if running; then pkill -9 -x zenoh-bridge-ro || true; sleep 1; fi
  if running; then
    echo "could not stop the bridge, still running as pid $(pgrep -x zenoh-bridge-ro | tr '\n' ' ')" >&2
    exit 1
  fi
fi
if [ "${1:-start}" = stop ]; then echo "no bridge running"; exit 0; fi

if [ ! -x "$BRIDGE" ]; then
  curl -fsSL -o "$HERE/$ZIP" \
    "https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds/releases/download/$VERSION/$ZIP"
  echo "$SHA256  $HERE/$ZIP" | sha256sum -c -
  python3 -m zipfile -e "$HERE/$ZIP" "$HERE"
  chmod +x "$BRIDGE"
fi

# The driver keeps its ROS traffic on loopback, so the bridge must join it there.
# The config file's ros_localhost_only key is ignored by this version: use the variable.
ROS_DISTRO=humble ROS_LOCALHOST_ONLY=1 setsid nohup "$BRIDGE" -c "$HERE/ember.json5" \
  < /dev/null > "$HERE/bridge.log" 2>&1 &
sleep 6
running || { tail -5 "$HERE/bridge.log"; exit 1; }
echo "bridge running, log in $HERE/bridge.log. Routes to the driver so far:"
grep -o 'Route [A-Za-z]* (.*) created' "$HERE/bridge.log" || echo "none: is the driver running?"
