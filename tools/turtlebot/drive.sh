#!/bin/sh
# Keyboard driving for the TurtleBot, inside its ROS container (domain 73, localhost-only).
# On the robot:     sudo sh drive.sh
# From the laptop:  ssh -t ember@ember sudo sh drive.sh
# Keys (turtlebot3_teleop): w/x faster/slower forward, a/d turn left/right, s or space stop,
# Ctrl-C quits (it sends a stop as it exits).
C=eecs106a-turtlebot3
ROS='. /opt/ros/humble/setup.bash; . /root/turtlebot3_ws/install/setup.bash'

# After a power cycle the container is stopped: start it, which reruns the robot bringup.
if [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" != "true" ]; then
  echo "The robot's ROS container ($C) is not running. Starting it..."
  docker start "$C" >/dev/null || { echo "Could not start $C."; exit 1; }
fi

# Wait for the wheel driver node before handing over the keys.
i=0
until docker exec "$C" bash -c "$ROS; ros2 node list 2>/dev/null" | grep -q turtlebot3_node; do
  i=$((i + 1))
  if [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" != "true" ]; then
    echo "$C stopped while starting. Its last log lines:"; docker logs --tail 30 "$C"; exit 1
  fi
  if [ "$i" -ge 30 ]; then
    echo "turtlebot3_node did not appear in 60 s. Last log lines of $C:"; docker logs --tail 30 "$C"; exit 1
  fi
  [ "$i" -eq 1 ] && echo "Waiting for the wheel driver (turtlebot3_node)..."
  sleep 2
done

exec docker exec -it -e TURTLEBOT3_MODEL=burger "$C" bash -c "$ROS; ros2 run turtlebot3_teleop teleop_keyboard"
