#!/bin/bash
# Show the field map dashboard for a ROS stack that is ALREADY running in another container,
# without launching a second stack.
#   bash tools/field_map/attach.sh <ros-container>   start the dashboard, then open the printed URL
#   bash tools/field_map/attach.sh stop              remove the two containers it started
# It starts eye-fieldmap-dash (shares <ros-container>'s network, runs only field_map_node) and
# eye-fieldmap-fwd (publishes the page on 127.0.0.1:$PORT). It only listens: Drive is off, it
# creates no publishers, and it opens no second connection to the robots. The page stops if the
# target container is recreated (run stop, then attach again). The target's stack must use FastDDS
# (rmw_fastrtps, the Humble default).
# Env: PORT (8770), IMAGE (default: the target's image), TAGS_FILE, MARGIN.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash on Windows would rewrite the container paths below

DASH=eye-fieldmap-dash
FWD=eye-fieldmap-fwd
PORT=${PORT:-8770}

if [ "${1:-}" = stop ]; then
  for name in "$DASH" "$FWD"; do
    if docker inspect "$name" > /dev/null 2>&1; then docker rm -f "$name"; fi
  done
  exit 0
fi
TARGET=${1:?usage: attach.sh <ros-container> | attach.sh stop}

here=$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))
repo=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd))

if [ "$(docker inspect -f '{{.State.Running}}' "$TARGET" 2>/dev/null)" != true ]; then
  echo "container '$TARGET' is not running" >&2; exit 1
fi
for name in "$DASH" "$FWD"; do
  if docker inspect "$name" > /dev/null 2>&1; then
    echo "container '$name' already exists: run 'bash tools/field_map/attach.sh stop' first" >&2; exit 1
  fi
done

NETWORK=$(docker inspect -f '{{range $n, $v := .NetworkSettings.Networks}}{{$n}} {{$v.IPAddress}}{{"\n"}}{{end}}' "$TARGET" | head -n 1)
IP=${NETWORK#* }
NETWORK=${NETWORK%% *}
if [ -z "$NETWORK" ] || [ -z "$IP" ] || [ "$IP" = "$NETWORK" ] || [ "$NETWORK" = host ] || [ "$NETWORK" = none ]; then
  echo "container '$TARGET' has no bridge-network IP address (host networking, or it shares another container's network)" >&2
  exit 1
fi
DOMAIN=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$TARGET" | sed -n 's/^ROS_DOMAIN_ID=//p' | head -n 1)
DOMAIN=${DOMAIN:-0}
IMAGE=${IMAGE:-$(docker inspect -f '{{.Config.Image}}' "$TARGET")}

env_args=(-e "PORT=$PORT")
[ -n "${TAGS_FILE:-}" ] && env_args+=(-e "TAGS_FILE=$TAGS_FILE")
[ -n "${MARGIN:-}" ] && env_args+=(-e "MARGIN=$MARGIN")

docker run -d --name "$DASH" --cpus 1.5 --network "container:$TARGET" \
  -e "ROS_DOMAIN_ID=$DOMAIN" "${env_args[@]}" \
  -v "$repo:/repo:ro" "$IMAGE" bash /repo/tools/field_map/dash_only.sh > /dev/null
docker run -d --name "$FWD" --cpus 0.5 --network "$NETWORK" -p "127.0.0.1:$PORT:$PORT" \
  -v "$here/forward.py:/forward.py:ro" "$IMAGE" python3 /forward.py "$IP:$PORT" "$PORT" > /dev/null

echo "started $DASH (ROS domain $DOMAIN, network of $TARGET) and $FWD"
echo "the first start builds the workspace; check progress with: docker logs -f $DASH"
echo "open http://127.0.0.1:$PORT/"
echo "stop with: bash tools/field_map/attach.sh stop"
