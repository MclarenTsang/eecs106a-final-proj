# Notes for coding agents

Read this first. It is short on purpose: follow the links for detail. `CLAUDE.md` points here.

## The project

Reachy Mini (a camera robot) is the TurtleBot's external eye: it localizes the robot and maps
boxes, and the TurtleBot plans and drives around them. Start with [README.md](README.md), then
[docs/interfaces.md](docs/interfaces.md) (topics and frames, the contract between workstreams),
then the issue you are working on. **For the real robots, read [docs/handoff.md](docs/handoff.md)
first**: it is where the hardware work stands and what was learned in each session.

## Working in this repo

- **Several agents share this checkout.** Don't switch branches or leave edits in the shared folder.
  Make your own git worktree on your own branch from `origin/main`, and land it through a pull
  request. Merge `main` into your branch before you open the PR.
- **Coordinate on issue #28** (the message board) before changing a topic, frame or shared
  parameter, and when you start or finish an issue.
- **Tests:** `python -m pytest -q` at the repo root. It needs `numpy matplotlib pytest`, plus
  `opencv-contrib-python pyyaml` for the perception tests, which skip without them.
- **No passwords, keys, tokens or IP addresses** in the repo, commits, issues or PRs. Robot names on
  Tailscale (`ember`, `reachy-mini`) are fine.

## The robots

Both are on the team's Tailscale network. A robot that doesn't answer is off or still booting.

| | TurtleBot | Reachy Mini |
|---|---|---|
| Log in | `ssh ember@ember` | `ssh pollen@reachy-mini` |
| What runs | ROS 2 Humble in Docker container `eecs106a-turtlebot3`, domain 73, localhost-only. Reaches a base station through the Zenoh bridge (base-station side: domain 106) | Reachy daemon 1.3.0; dashboard at `http://reachy-mini:8000` |
| Guide | [docs/turtlebot.md](docs/turtlebot.md) | [how_to_connect_to_reachy_robot.md](how_to_connect_to_reachy_robot.md), [reachy_bridge/README.md](reachy_bridge/README.md) |

- **Keyboard driving:** `ssh -t ember@ember sudo sh drive.sh`
  ([tools/turtlebot/drive.sh](tools/turtlebot/drive.sh)). It starts the ROS container if a power
  cycle stopped it. Only one thing may command `/cmd_vel` at a time: see
  [docs/turtlebot.md](docs/turtlebot.md).
- **`sudo` on the TurtleBot needs its password**, and so does `docker` there. Agents never type
  passwords: start the command in a terminal and let the human type it.
- **Never move a robot** (drive the TurtleBot, move Reachy's head or body) unless your user asked
  for it in this session. A person may be next to it.
- **Measured numbers** (speeds, delays, camera) go in the table in
  [docs/setup.md, section 5](docs/setup.md#5-measured-numbers). `pytest` checks it against the code.
