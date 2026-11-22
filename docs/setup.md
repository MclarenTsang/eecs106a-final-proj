# Setup

Pick the option that matches what you have. Option 1 is enough to work on any of the maths.

## 1. No ROS (any laptop, any OS)

Needs Python 3.10 or newer.

```bash
git clone git@github.com:MclarenTsang/eecs106a-final-proj.git
cd eecs106a-final-proj
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install numpy matplotlib pytest
pytest
python tools/run_sim.py --scenario realistic --plot run.png
```

`pytest` at the repo root runs every package's tests. No install step: `conftest.py` sets the paths.

## 2. ROS 2 Humble (lab machines, or Ubuntu 22.04)

The repo root is the colcon workspace, as in the labs.

```bash
cd eecs106a-final-proj
rosdep install --from-paths src --ignore-src -y     # first time only
colcon build --symlink-install
source install/setup.bash
ros2 launch eye_bringup sim.launch.py
```

`--symlink-install` means Python edits take effect without rebuilding. Rebuild after adding a file,
an entry point or a launch file.

Run one node on its own, as in the labs:

```bash
ros2 run eye_control controller_node --ros-args -p controller:=feedback_lin
```

## 3. ROS 2 in Docker (Windows or Mac, no ROS install)

```bash
docker run -it --rm -v "${PWD}:/ws" -w /ws ros:humble-ros-base bash
# inside the container:
colcon build && source install/setup.bash
pytest
ros2 launch eye_bringup sim.launch.py
```

The image already has numpy, pytest and tf2. It does not have OpenCV: run the `rosdep install` line
from option 2 before working on perception. No RViz this way. Use it to check that your node builds
and talks to the others.

Known problem: on Docker Desktop for Windows, ROS timers can fire late, because the virtual
machine's clocks disagree. The simulator catches up, but a run can look jerky. It is the machine,
not the code.

## 4. The real robots

Hardware lives at Sam's place. Login details and addresses are shared in the team chat, **never in
this repo**.

- TurtleBot: bring it up as in the labs, then `ros2 launch eye_bringup robot.launch.py`. This launch
  file has not been run on hardware yet.
- Reachy Mini: its SDK needs a newer Python than ROS 2 Humble has, so it runs in its own virtual
  environment. See [reachy_bridge/README.md](../reachy_bridge/README.md).

## Add a node

1. Put the maths in a plain Python file in your package and test it with pytest.
2. Wrap it in a node file. Copy `ekf_node.py` or `planner_node.py` for the pattern.
3. Add the entry point to the package's `setup.py`.
4. Add it to a launch file in `eye_bringup`.
5. If it publishes or reads a new topic, add it to [interfaces.md](interfaces.md) and tell the team.
