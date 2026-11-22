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
```

Each run prints one line: reached or not, time, goal error, EKF error, closest approach to a box,
number of replans, number of fixes.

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

In RViz: set the fixed frame to `world`. Point the "2D Goal Pose" tool at `/goal` to send a new goal.
Use "Publish Point" to move the nearest box to where you click. `/sim/ground_truth` is the true pose.

## Scenarios

| Name | Arena | What it tests |
|---|---|---|
| `floor` | 2 × 1.5 m, 2 boxes | Floor tier. Fixed head, whole arena in view. |
| `realistic` | 3 × 2 m, 4 boxes | Realistic tier. Arena wider than one view; the head follows the robot. |
| `replan` | 3 × 2 m | A box is dropped into the path at 9 s. |
| `occlusion` | 3 × 2 m, 4 boxes | The eye sees nothing for 3 s. Odometry has to carry the robot. |
| `low_camera` | 3 × 2 m, 4 boxes | Camera 0.25 m up. Boxes hide the robot and the floor behind them. |

Add a scenario in [scenarios.py](../src/eye_sim/eye_sim/scenarios.py). It is a plain dictionary.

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
measure the real robots. **Replace them with measured values after the first hardware session.**

## Use it from Python

```python
from eye_sim.scenarios import SCENARIOS
from eye_sim.simulator import SimConfig, Simulator

sim = Simulator(SimConfig.from_dict(SCENARIOS['realistic']), seed=0)
out = sim.step((0.1, 0.0))        # (v, w) in, one 20 ms step
out.truth, out.odom, out.scan, out.fixes, out.grid
```

`tools/run_sim.py` is the full example: it connects the simulator to the EKF, costmap, planner and
controller.

## Not modelled yet

- Log replay: feeding recorded real data through the same nodes. Next on the list.
- Images. Perception is tested on recordings, not here.
- Wrong tag detections, motion blur, lighting.
