#!/usr/bin/env bash
# End-to-end ROS check. Run from the repository root with the workspace sourced.
set -euo pipefail
export ROS_LOCALHOST_ONLY=1
work=$(mktemp -d)
sim_pid=
bag_pid=
cleanup() {
  for pid in "$bag_pid" "$sim_pid"; do
    [[ -n "$pid" ]] || continue
    kill -TERM -- "-$pid" 2>/dev/null || true
    timeout 10 tail --pid="$pid" -f /dev/null || kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  timeout 5 ros2 daemon stop >/dev/null 2>&1 || true
  if [[ ${KEEP_ROS_SMOKE:-0} == 1 ]]; then
    echo "Retained smoke artifacts: $work"
  else
    rm -rf "$work"
  fi
}
trap cleanup EXIT
cat >"$work/qos.yaml" <<'EOF'
/goal:
  durability: transient_local
  reliability: reliable
  history: keep_last
  depth: 1
/scan:
  durability: volatile
  reliability: best_effort
  history: keep_last
  depth: 10
EOF
setsid ros2 bag record --qos-profile-overrides-path "$work/qos.yaml" -o "$work/bag" \
  /odom /scan /eye/robot_fix /eye/obstacle_grid /cmd_vel /goal \
  /sim/ground_truth /state /lidar_map >"$work/bag.log" 2>&1 &
bag_pid=$!
# The field map node runs too, on the floor scenario's 2.0 x 1.5 arena (sim.launch.py defaults to 3.0 x 2.0).
setsid ros2 launch eye_bringup sim.launch.py scenario:=floor arena_width:=2.0 arena_height:=1.5   field_map:=true field_map_dir:="$work/field_map" >"$work/sim.log" 2>&1 &
sim_pid=$!
# The Floor route takes about 30 seconds at the default speed; allow startup and
# slower CI hosts plenty of time while keeping a hard upper bound.
sleep 75
kill -INT -- "-$bag_pid" 2>/dev/null || true
timeout 10 tail --pid="$bag_pid" -f /dev/null || { kill -KILL -- "-$bag_pid" 2>/dev/null || true; exit 1; }
wait "$bag_pid" || { cat "$work/bag.log"; exit 1; }
bag_pid=
for file in map.png index.html; do
  [[ -s "$work/field_map/$file" ]] || { echo "field map: $file missing or empty"; cat "$work/sim.log"; exit 1; }
done
python3 tests/ros_navigation_smoke.py "$work/bag" || { cat "$work/sim.log"; cat "$work/bag.log"; exit 1; }
