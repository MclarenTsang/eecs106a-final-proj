# Interfaces

The contract between workstreams. If your node publishes or reads one of these, it must match this
page. The simulator already does.

## Frames

| Frame | What it is |
|---|---|
| `world` | Fixed to the arena. Origin at one corner, x along the long side, z up. Set by the floor anchor tags. |
| `odom` | Where the TurtleBot's odometry started. Drifts. |
| `base_footprint` | The TurtleBot, on the floor, x forward. |
| `base_scan` | The LiDAR. |

TF tree: `world -> odom -> base_footprint -> base_scan`.

- `world -> odom` comes from `ekf_node`. It is the correction for odometry drift.
- `odom -> base_footprint` comes from the TurtleBot (or `sim_node`).

## Topics

| Topic | Type | From | To |
|---|---|---|---|
| `/eye/robot_fix` | `PoseWithCovarianceStamped` | perception | EKF, head tracker, field_map_node |
| `/eye/last_absolute_fix` | `sensor_msgs/TimeReference` | EKF | controller |
| `/eye/camera_pose` | `PoseStamped` | perception | head tracker, logging, field_map_node |
| `/eye/obstacle_grid` | `OccupancyGrid` | perception | planner, field_map_node |
| `/eye/objects` | `std_msgs/String` (JSON) | perception, simulator | `object_goal_node`, field_map_node (map layer and the page's search) |
| `/eye/goal_object` | `std_msgs/String` | operator, field_map_node (the page's Drive and Stop buttons, only with `field_map_drive:=true`) | `object_goal_node` |
| `/eye/goal_status` | `std_msgs/String` (JSON) | `object_goal_node` | field_map_node (status line on the page), operator |
| `/eye/reset` | `std_msgs/Empty` | field_map_node (the page's Reset run button), operator | EKF (forgets its pose until the next camera fix), field_map_node (clears the map, trails, fixes, objects and clock) |
| `/eye/head_cmd` | `std_msgs/Float64` | head tracker | Reachy bridge or simulator |
| `/odom` | `Odometry` | TurtleBot or simulator | EKF, field_map_node |
| `/scan` | `LaserScan` | TurtleBot or simulator | controller, planner (LiDAR layer of the costmap), EKF (scan matching), field_map_node |
| `/state` | `Odometry` | EKF | planner, controller, head tracker, field_map_node |
| `/costmap` | `OccupancyGrid` | planner | RViz, logging |
| `/lidar_map` | `OccupancyGrid` | planner | EKF (scan matching) |
| `/plan` | `Path` | planner | controller, field_map_node |
| `/eye/plan_goal` | `PoseStamped` | planner | controller |
| `/replan_request` | `PoseArray` | controller | planner |
| `/cmd_vel` | `Twist` | controller | TurtleBot or simulator |
| `/goal` | `PoseStamped` | RViz, simulator or `object_goal_node` | planner and controller, field_map_node |
| `/image_raw`, `/camera_info` | `Image`, `CameraInfo` | Reachy bridge | perception, field_map_node (`/image_raw` only, for the page's camera preview) |

Simulator only: `/sim/ground_truth` (`Odometry`, the true pose) and `/clicked_point` (moves a box).

## Details that matter

**`/eye/robot_fix`** Robot pose in `world`. The header stamp is the time the image was **captured**,
not the time the message was sent. Delay compensation in the EKF depends on it. Covariance is 6×6;
only x, y and yaw are used (rows 0, 1, 5).

**`/eye/camera_pose`** Camera pose in `world`, stamped with the image's capture time. Orientation is
the camera *body* frame: x along the view, y left, z up (the simulator's convention), not the OpenCV
optical frame. perception publishes it only on frames where a floor anchor is visible. Only the
position is used today.

**`/eye/obstacle_grid`** In `world`. Cell values: `0` free, `100` blocked, `-1` not seen. The planner
keeps the last known value of every cell, because the eye only sees part of the arena at a time.

**`/eye/objects`** What YOLO saw in one image, as JSON in `world`:
`{"stamp": 12.345, "frame": "world", "objects": [{"label": "bottle", "confidence": 0.82, "x": 1.2, "y": 0.8, "z": 0.1, "radius": 0.06}]}`.
`stamp` is the image's capture time in seconds. `radius` is half the larger footprint side, in
metres. Published every time YOLO ran on an image, with an empty `objects` list when it saw
nothing. Same detections as `/eye/obstacles`, with labels.

**`/eye/goal_object`** The class name to drive to, as plain text (for example `bottle`). Case and
surrounding spaces are ignored. `object_goal_node` looks for it in `/eye/objects`, waits until its
position is steady, then publishes a `/goal` 0.30 m of clear floor short of it. With the planner
and controller running, **a search makes the robot drive**. An empty string stops the search. A new
name or an empty string cancels the goal sent for the old one, with one `/goal` whose frame is
`cancel`, so the robot stops until the new object is found. Sending the same name again searches
again.

**`/eye/goal_status`** JSON, 2 times a second and at once on any change:
`{"target": "bottle", "state": "searching", "message": "...", "seen": ["bottle", "chair"], "object": [1.2, 0.8], "goal": [1.0, 0.9]}`.
`state` is `idle` (no target), `searching` or `found`. `message` is one plain sentence for the
operator. `seen` lists the labels detected in the last 5 seconds. `object` and `goal` are `null`
until known. `target` is `""` when idle.

**`/eye/head_cmd`** Pan angle in radians, relative to the direction Reachy's base faces. Positive is
counter-clockwise seen from above. Reachy's body does not turn all the way round: the limit is a
parameter (`pan_limit_deg`).

**`/state`** Robot pose in `world`, one message per `/odom` message. Nothing is published until the
first camera fix arrives.

**`/eye/last_absolute_fix`** carries the accepted camera capture in `time_ref` and the first odometry state incorporating it in `header.stamp`. Repeated status and LiDAR corrections cannot renew the camera capture time. The controller checks both camera age and planar state covariance.

**`/plan`** carries points in `world`. An empty path means no route and stops the controller. Each nonempty path has a companion `/eye/plan_goal` with the same header and the original requested position. A frontier endpoint can differ from this position, and so can the end of a path to a blocked goal (inside a keep-out zone or walled off): the planner then routes to the nearest reachable point, the controller drives it and waits there, and the planner publishes a new path, with a new stamp, when a better one opens (it looks every 0.5 s). The planner tries the normal `margin` (7.5 cm) first, then `tight_margin` (5 cm) for gaps the normal one closes. The tight margin is for gaps only: a goal inside the normal keep-out zone gets the short route, never a squeeze toward it. Both are `planner_node` parameters. Publish clicked goals in `world`. Legacy empty frame IDs use world coordinates.

**Laser placement.** The hardware launch takes `laser_x`, `laser_y` (metres) and `laser_yaw` (radians) relative to the axle. Use the measured base-to-laser transform for mapping, ICP, control and replay. The planner interpolates the axle pose at the scan header time and clears only observed bearings. One pose represents the whole scan.

**`/replan_request`** Sent by the controller after it was stuck behind the LiDAR stop and backed
away. The poses (only positions are used) are the LiDAR hits in front of the robot, in `world`.
The planner marks those cells blocked for `mark_lifetime` seconds (a `planner_node` parameter, default 30) and plans a new path. An empty array
just asks for a replan. Stand-in until the costmap's LiDAR layer (D1) is proven on hardware.

**`/lidar_map`** The planner's LiDAR layer in `world`, on the same cells as `/eye/obstacle_grid`:
`0`-`100` the probability that the cell is occupied (from the log-odds, rounded up, so `> 70` is
exactly what the planner treats as an obstacle), `-1` never seen. Published after each `/scan` is
added to the map, with that scan's time in the header. The EKF matches each scan to the map **as it
was before that scan**, so it uses the newest map stamped earlier than the scan; a map that already
holds the scan would only agree with itself. The EKF ignores scans until a map has arrived, and
always when `scan_matching` is false.

**`/goal`** In `world`. RViz's "2D Goal Pose" tool publishes to `/goal_pose` by default. Change it to
`/goal` in the Tool Properties panel. `object_goal_node` publishes here too. A `/goal` in any other
frame (it uses `cancel`) makes the planner publish an empty plan and the controller drop its goal.

**`/scan`** Uses the sensor-data QoS (best effort), as on the TurtleBot. Subscribe with
`qos_profile_sensor_data` or you will receive nothing.

## Parameters

Shared values live in [src/eye_bringup/config/params.yaml](../src/eye_bringup/config/params.yaml).
Tag IDs, sizes and positions live in
[src/eye_perception/config/tags.yaml](../src/eye_perception/config/tags.yaml). The tag layout there
is a placeholder until the tags are stuck on and measured.


### Reachy head telemetry

The ROS TCP client publishes `/eye/head_yaw` as `geometry_msgs/Vector3Stamped`. Its `vector.z`
holds the SDK head yaw in radians relative to the Reachy base. The header matches the image
stamp and optical frame ID. With a measured Reachy pan pivot and a recent anchor observation,
perception uses this yaw to bridge a short anchor dropout. The fallback assumes a fixed pan pivot and constant camera pitch and roll.
