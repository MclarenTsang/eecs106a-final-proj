#!/bin/bash
# Runs INSIDE a container (started by attach.sh): one field_map_node that listens on an existing
# ROS graph. It starts no other node, connects to no robot, and has Drive off (so it creates no
# publisher of its own). The repo is mounted read-only at /repo.
# Optional env: TAGS_FILE, PORT, MARGIN (metres shown round the arena).
TAGS_FILE=${TAGS_FILE:-/repo/src/eye_perception/config/tags_course.yaml}
PORT=${PORT:-8770}
MARGIN=${MARGIN:-2.5}
case "$MARGIN" in *[.]*) ;; *) MARGIN="$MARGIN.0" ;; esac   # the parameter must be a float

source /opt/ros/humble/setup.bash
mkdir -p /tmp/ws/src; cp -r /repo/src/* /tmp/ws/src/
cd /tmp/ws
colcon build --parallel-workers 1 > /tmp/dash_build.log 2>&1 \
    || { tail -40 /tmp/dash_build.log; exit 1; }
source install/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=/repo/tools/field_map/udp_only.xml
exec ros2 run eye_bringup field_map_node --ros-args \
    -p tags_file:="$TAGS_FILE" -p output_dir:=/tmp/field_map -p margin:="$MARGIN" \
    -p host:=0.0.0.0 -p port:="$PORT" -p drive:=false
