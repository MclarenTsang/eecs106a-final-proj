# Reachy Mini as the TurtleBot's external eye

EECS C106A, Fall 2026, final project.

A Reachy Mini sits at the edge of a floor arena and is the TurtleBot's navigation system. Its camera
finds the robot and the boxes and turns to follow the robot. The TurtleBot adds odometry and LiDAR,
plans a path around the boxes and drives it.

![A simulated run: a box is dropped into the path and the robot replans](docs/img/sim_replan.png)

## Read first

| Doc | What it is |
|---|---|
| [docs/plan.pdf](docs/plan.pdf) | The three-page plan: requirements, task split, timeline. |
| [SPEC.md](SPEC.md) | The long version. |
| [docs/setup.md](docs/setup.md) | Install, build, test. |
| [docs/interfaces.md](docs/interfaces.md) | Topics and frames. The contract between workstreams. |
| [docs/simulator.md](docs/simulator.md) | How to use the simulator, and how to replay recorded data. |
| [docs/control.md](docs/control.md) | The controllers, speed limits, getting unstuck, and which controller we use. |

## Try it in two minutes (no ROS needed)

```bash
pip install numpy matplotlib pytest
pytest                                                    # about 110 tests
python tools/run_sim.py --scenario replan --plot run.png  # whole loop, saves a picture
python tools/run_sim.py --record run.npz && python tools/replay.py run.npz --plot replay.png
```

## Run it in ROS 2 Humble

```bash
colcon build --symlink-install && source install/setup.bash
ros2 launch eye_bringup sim.launch.py scenario:=replan
```

This starts the simulator, EKF, planner and controller. The robot drives to the scenario's goal.

## How it fits together

```
camera -> perception -> EKF -> costmap -> A* -> controller -> wheels
                         ^        ^                  ^
                     odometry   LiDAR              LiDAR (slow down, stop)
head tracker -> Reachy's head (keeps the robot in view)
```

Each package keeps its maths in plain Python files (numpy only, tested with pytest) and wraps them in
a thin ROS node. **The simulator publishes the same topics as the hardware**, so every node runs
unchanged against either.

## Layout and status

| Folder | Workstream | Owner | Status |
|---|---|---|---|
| `src/eye_sim` | E · Simulator | Mclaren | Working. Six scenarios. Numbers are guesses until measured (E4). |
| `src/eye_control` | E · Control | Mclaren | Working: pure pursuit, feedback linearization, LiDAR stop, speed and acceleration limits, recovery when stuck. |
| `src/eye_estimation` | C · Estimation, head tracking | open | Working EKF (late camera fixes applied at their capture time) and baseline head tracker. |
| `src/eye_planning` | D · Costmap, planning | open | Working baseline costmap, A*, replanning. No LiDAR layer yet. |
| `src/eye_mission` | D · Voice command (Reach tier) | open | A command parser only (D5): spoken text to a target name, tested on written phrasings. No speech model, no microphone, no node. The mission state machine (D6: turn to the speaker, scan, drive to 0.3 m from the target, confirm by LiDAR range, report) exists and is tested in the simulator only, with a fixed fake target. |
| `src/eye_perception` | B · Perception | Mclaren (B1, B2, B3) | Tag detection, camera pose and robot fixes working on synthetic images (B2), on both OpenCV APIs. Obstacle grid from tagged boxes (B3) works on synthetic frames. Not yet run on real images. Tag-free obstacles (B5) are a skeleton. |
| `tools/calibrate_camera.py` | B | Mclaren | Checkerboard calibration to `camera.yaml` (B1). The checked-in `camera.yaml` is a placeholder until it's run on Reachy's camera. |
| `tools/perception_check.py` | B | Mclaren | Runs perception on saved frames (`view_camera.py --record`) and checks tag ranges against a tape (B1) and fixes against a checkpoint (B2). |
| `tools/make_tags.py` | A | Mclaren | Print-ready tag sheets from `tags.yaml` (300 dpi PNG, one per id, with the size and a 100 mm ruler to check the print scale). The tags are not printed or measured yet (A4). |
| `reachy_bridge` | A · Hardware, integration | Mclaren, with Sam | Connects to the robot and reads the head angle. No camera stream or ROS side yet. |
| `src/eye_bringup` | A | Mclaren, with Sam | `sim.launch.py` works. `robot.launch.py` is untested. |
| `tools/run_sim.py` | E | Mclaren | The whole loop with no ROS. |
| `tools/replay.py` | E | Mclaren | Plays a recording (from the simulator or a ROS bag) through the same stack. |
| `tools/compare_controllers.py`, `tools/fit_params.py` | E | Mclaren | Controller comparison figure; measures the simulator's numbers from a recording. |

**Tasks are GitHub issues**, one per task, labelled by workstream. To claim one, assign yourself.
Search for `TODO(B)`, `TODO(C)`, `TODO(D)` to find where your workstream starts in the code.

The navigation stack has not run on the real robots yet. The TurtleBot does not run ROS 2 itself
(see [docs/setup.md](docs/setup.md), section 4), so issue A1 comes first.

## Rules

- Do not change a topic in [docs/interfaces.md](docs/interfaces.md) without telling the team.
- Run `pytest` before you push.
- No passwords, IP addresses or other secrets in the repo. One exception: a robot's factory default
  login that the vendor publishes, such as Reachy's in
  [how_to_connect_to_reachy_robot.md](how_to_connect_to_reachy_robot.md). Never a password we set
  ourselves, and never a Wi-Fi password.
