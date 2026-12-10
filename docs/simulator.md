# Simulator

A 2D stand-in for the arena, the TurtleBot and Reachy's eye. It exists so nobody has to wait for the
hardware. It publishes the same topics as the real robots (see [interfaces.md](interfaces.md)).

It is not Gazebo. There are no images: the simulator produces the *outputs* of perception (robot
fixes and an obstacle grid) with realistic noise, delay and blind spots. Perception itself is tested
on recorded images.

## Two ways to run it

**Without ROS.** One process, runs faster than real time, good for tuning and tests.

```bash
python tools/run_sim.py --scenario replan --plot run.png
python tools/run_sim.py --scenario realistic --controller feedback_lin --runs 10
python tools/run_sim.py --scenario realistic --height 0.25      # camera on the floor
python tools/run_sim.py --scenario realistic --no-lidar
python tools/run_sim.py --scenario occlusion --no-scan-matching # EKF on camera fixes only, no LiDAR fix
python tools/run_sim.py --scenario stuck --no-recovery          # watch it park in front of the box
python tools/run_sim.py --scenario realistic --tracker          # head turned by head_tracker.py, not the simulator
python tools/run_sim.py --scenario realistic --record run.npz   # save the sensor data for replay
```

Each run prints one line: reached or not, time, goal error, EKF error, closest approach to a box,
number of replans, how long the planner took to produce a new path after a box was moved (when
the scenario moves one), number of fixes, and the number of recoveries if there were any.

**With ROS.** Real nodes, real topics, real time.

```bash
ros2 launch eye_bringup sim.launch.py scenario:=replan
ros2 launch eye_bringup sim.launch.py controller:=feedback_lin eye_mode:=commanded
```

| Launch argument | Default | Meaning |
|---|---|---|
| `scenario` | `realistic` | Which arena. See below. |
| `controller` | `pure_pursuit` | Or `feedback_lin`. |
| `seed` | `0` | Same seed, same noise. |
| `eye_mode` | `scenario` | `fixed` head, `auto` (simulator's own tracker), or `commanded` (obeys `head_tracker_node`). |
| `eye_height` | `-1.0` | Camera height in m. Below 0 keeps the scenario's value. |
| `rviz` | `false` | `true` opens RViz with `src/eye_bringup/rviz/eye.rviz`. |
| `goal_object` | empty | Label to drive to, for example `bottle`. Empty waits for one on `/eye/goal_object`. |
| `auto_goal` | `true` | Send the scenario's own goal at start. `false` when searching for an object. |

With `rviz:=true` the config already has fixed frame `world`, a top-down view of the arena, and the "2D Goal Pose" tool on `/goal`:
click to send a new goal. "Publish Point" moves the nearest box to where you click. `/sim/ground_truth` is the true pose.
`robot.launch.py` takes the same argument. Rebuild once after pulling this (`colcon build --symlink-install`) so the config is installed.

## Scenarios

| Name | Arena | What it tests |
|---|---|---|
| `floor` | 2 × 1.5 m, 2 boxes | Floor tier. Fixed head, whole arena in view. |
| `realistic` | 3 × 2 m, 4 boxes | Realistic tier. Arena wider than one view; the head follows the robot. |
| `replan` | 3 × 2 m | A box is dropped into the path at 9 s. |
| `occlusion` | 3 × 2 m, 4 boxes | The eye sees nothing for 3 s. Odometry has to carry the robot. |
| `low_camera` | 3 × 2 m, 4 boxes | Camera 0.25 m up. Boxes hide the robot and the floor behind them. |
| `stuck` | 3 × 2 m, 4 boxes | One box is invisible to the eye. The LiDAR stop halts the robot; recovery backs off and replans (E2). |
| `hidden_box` | 3 × 2 m, 5 boxes | A taller near box hides a short box from the 0.75 m camera. LiDAR finds the obstacle while the camera continues tracking the robot. |
| `crowded` | 3 × 2 m, 2 boxes | The only way to the goal is a 0.34 m gap, too narrow for the normal clearance (0.36 m) but open at the tight one (5 cm, 0.31 m). The planner squeezes through, then switches to a wider route. |
| `search` | 3 × 2 m, 3 labelled objects | A `bottle`, a `backpack` and a `chair`, well apart. For the object search below. |

Add a scenario in [scenarios.py](../src/eye_sim/eye_sim/scenarios.py). It is a plain dictionary.
A box with `visible=False` is one perception misses (no tag, failed segmentation): the eye neither
sees it nor is blocked by it, but the robot and the LiDAR hit it. A box with `label='bottle'` is
reported under that name on `/eye/objects`.

## Search for an object in the simulator

```bash
ros2 launch eye_bringup sim.launch.py scenario:=search auto_goal:=false
ros2 topic pub --once /eye/goal_object std_msgs/msg/String "data: bottle"     # second terminal
```

The names are `bottle`, `backpack` and `chair`. The simulated robot drives to the one you name and
stops 0.30 m short of it. An empty name (`"data: ''"`) cancels. `goal_object:=bottle` on the launch
line does the same search from the start.

The simulator has no YOLO. It publishes `/eye/objects` itself, listing every obstacle in the world
with its label at its true position. Obstacles without a label are called `box`. A box moved with
RViz "Publish Point" moves in the list too.

## Replay

Replay plays recorded data through the same EKF, costmap, planner and controller code, so you can
test on real data without the robots. It is open loop: the controller works out what it would have
sent, but the recorded robot moves the way it really moved. The EKF track, the map and the plans
are what the stack makes of that data.

```bash
python tools/run_sim.py --scenario realistic --record run.npz    # a recording from the simulator
python tools/replay.py run.npz --plot replay.png                 # the same picture as run_sim
python tools/replay.py run.npz --controller feedback_lin --goal 2.5 1.0
```

From the real robots, record a bag on the base station and convert it (needs ROS 2, once):

```bash
ros2 bag record -o run1 /odom /scan /eye/robot_fix /eye/obstacle_grid /cmd_vel /goal
python3 tools/bag_to_recording.py run1 run1.npz
python tools/replay.py run1.npz --plot run1.png                  # any laptop from here on
```

Any topic may be missing. A bag with only `/odom` and `/scan` (teleop, before perception works)
replays on odometry alone. `bag_to_recording.py` has not met a real bag yet; expect to fix it on
the first data drop (A5). With ROS installed you can also skip all this and `ros2 bag play` the bag
straight into the real nodes.

The `.npz` format is in [recording.py](../tools/recording.py). `tools/fit_params.py run.npz`
measures rates, limits, noise and delay from a recording, for
[setup.md, "Measured numbers"](setup.md#5-measured-numbers).

## Ablation

What is each input to the pose estimate worth? `tools/ablation.py` runs ten seeds of `realistic`
and `occlusion` for five cases and saves the figure below (about a minute):

```bash
python tools/ablation.py                                  # writes docs/img/ablation_sim.png
python tools/ablation.py --seeds 2 --out /tmp/quick.png
```

![RMS estimate error per case and position error over time](img/ablation_sim.png)

The robot drives on each ablated estimate, so a case also shows how many of the runs reached the
goal. `run_sim.run` and `Stack` take `ekf_inputs='full'` (the default), `'odom'` (the first camera
fix, then odometry alone) or `'camera'` (no odometry: each fix replaces the estimate). Both also
turn scan matching off. The other cases use the existing switches `scan_matching=False` and
`use_lidar=False`.

The camera-only estimate holds its last fix through an occlusion. It reached 10/10 goals in both
layouts, with mean RMS position errors of 2.96 cm on Realistic and 8.45 cm on Occlusion. The full
estimate also reached 10/10 in each, with 0.42 cm and 0.47 cm RMS, respectively. Odometry-only
reached 1/10 in each layout. Runs that fail to arrive include the full 120 s timeout in their RMS.

## What is modelled

**Robot** ([robot.py](../src/eye_sim/eye_sim/robot.py)). Unicycle with TurtleBot3 Burger limits
(0.22 m/s, 2.84 rad/s), acceleration limits, wheel slip, and a 0.5 s command timeout. It stops when
it hits a box or wall and the run counts as a collision. Odometry is published at 30 Hz with a scale
error (1 % in distance, 2 % in turns) plus noise, so it drifts like the real thing.

**LiDAR** ([sensors.py](../src/eye_sim/eye_sim/sensors.py)). 360 beams, 5 Hz, 0.12 to 3.5 m, 1 cm
noise. Sees boxes and arena walls.

**Eye** ([sensors.py](../src/eye_sim/eye_sim/sensors.py)). One camera at a set position and height.

- Sees only inside a 75° field of view, between 0.3 and 4 m.
- The head turns at up to 90°/s and stops at ±155°.
- A box hides the robot, or the floor behind it, when it blocks the line of sight. This depends on
  camera height, which is what the height sweep measures.
- Robot fixes: 15 per second, each arriving about 0.15 s late (± 0.03 s), stamped with the capture
  time. 5 % are dropped.
- Fix noise grows with distance and shrinks with camera height. It comes from 1.5 px of image error
  pushed through the camera geometry, so a low camera gives poor range accuracy.
- Obstacle grid: 2 per second, 2.5 cm cells. Cells out of view or hidden are "not seen".

All numbers are fields of `RobotParams`, `LidarParams` and `EyeParams`. They are guesses until we
measure the real robots. **Replace them with measured values after the first hardware session**,
using `tools/fit_params.py` and the table in [setup.md](setup.md#5-measured-numbers). `pytest`
checks the table and the code agree.

## Use it from Python

```python
from eye_sim.scenarios import SCENARIOS
from eye_sim.simulator import SimConfig, Simulator

sim = Simulator(SimConfig.from_dict(SCENARIOS['realistic']), seed=0)
out = sim.step((0.1, 0.0))        # (v, w) in, one 20 ms step
out.truth, out.odom, out.scan, out.fixes, out.grid
```

`tools/run_sim.py` is the full example: it connects the simulator to the EKF, costmap, planner and
controller through [stack.py](../tools/stack.py), the same wiring `tools/replay.py` uses.

## Not modelled yet

- Images. Perception is tested on recordings, not here.
- Wrong tag detections, motion blur, lighting.
