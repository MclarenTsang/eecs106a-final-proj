# Control

How the TurtleBot follows the planner's path (workstream E). Code in
[src/eye_control](../src/eye_control/eye_control/), parameters in
[params.yaml](../src/eye_bringup/config/params.yaml).

The controller requires a route for the current goal, fresh state and scan data, and a recent accepted camera fix. The thresholds and robot checks are in the [demo guide](demo-audit.md#what-still-needs-the-robots).

1. **Tracker** turns the path and the EKF pose into `(v, w)`: pure pursuit or feedback
   linearization ([controllers.py](../src/eye_control/eye_control/controllers.py)).
2. **LiDAR speed scaling** slows down when something is within 0.5 m straight ahead and stops at
   0.2 m ([safety.py](../src/eye_control/eye_control/safety.py)).
3. **Recovery** takes over if that stop holds the robot still
   ([recovery.py](../src/eye_control/eye_control/recovery.py)).
4. **Command limiter** clips and ramps normal tracking commands. Localization uncertainty also scales the command. An expired input or a cleared route sends zero immediately. A blocked front or rear sector cancels velocity toward that obstacle. Measure the base's physical stopping distance separately.

## Limits

| Parameter | Value | Meaning |
|---|---|---|
| `v_max` | 0.20 m/s | top forward speed asked for |
| `w_max` | 2.0 rad/s | top turn rate |
| `a_max` | 0.8 m/s² | largest change of `v` per second |
| `alpha_max` | 5.0 rad/s² | largest change of `w` per second |
| `v_reverse` | 0.08 m/s | backing up, which only recovery does |

These are the TurtleBot3 Burger's spec minus headroom. **They are not measured yet**: the robot
model and its limits come from A1. When they are known, put them in
[setup.md, "Measured numbers"](setup.md#5-measured-numbers), in `Limits` in controllers.py and in
params.yaml. A test checks that params.yaml and `Limits` agree, and another that a full simulated
run respects nominal acceleration while preserving immediate stop commands.

## Getting unstuck

The LiDAR stop keeps the robot out of things the map does not show, such as a box perception
missed. On its own it would leave the robot parked in front of it. So:

1. **Stuck** means something is ahead (LiDAR scale below 1) and the robot has made less than
   5 cm of progress along its path for 3 s.
2. **Back away** 15 cm at 0.08 m/s. Stop early if the LiDAR sees something within 0.2 m behind,
   or after 4 s.
3. **Ask for a new path** on `/replan_request`, carrying the LiDAR hits within 0.6 m in front of
   the robot. The planner marks those cells blocked for the rest of the run and replans from where
   the robot is. If no new path comes within 2 s, try the old one again.

The `stuck` scenario tests this: a box the eye cannot see sits on the planned route.

```bash
python tools/run_sim.py --scenario stuck --plot stuck.png       # backs off once, reaches the goal
python tools/run_sim.py --scenario stuck --no-recovery          # parked until the 120 s timeout
```

The planner also integrates individual scans into the LiDAR layer. Recovery marks retain obstacles seen during a failed attempt.

## Pure pursuit or feedback linearization?

![Comparison of the two controllers](img/controller_comparison.png)

```bash
python tools/compare_controllers.py           # 10 seeds x 6 scenarios x 2 controllers, about a minute
```

Historical simulator comparison before the localization watchdog and camera-layout changes, with 10 seeds per scenario. Rerun the command above to measure the current revision.

| | Pure pursuit | Feedback linearization |
|---|---|---|
| Reached the goal | 60/60 | 60/60 |
| Path error, RMS | 2.0 cm | 1.5 cm |
| Worst path error (replan scenario) | 8.7 cm | 4.0 cm |
| Time to goal | 27.0 s | 28.5 s |
| Turn-rate change, RMS (smoothness) | 1.07 rad/s² | 2.59 rad/s² |

**For the demo: pure pursuit.** Both are equally reliable and both stay far inside the 10 cm goal
tolerance. Feedback linearization follows the path more tightly, most of all on sharp corners,
where pure pursuit cuts inside by up to about 9 cm. But it works the steering about 2.4 times as
hard. Jerky turning blurs the tags in Reachy's images, makes the wheels slip (worse odometry), and
asks more of the head tracker. Pure pursuit is also a little faster. The planner already keeps
7.5 cm of margin plus a cost that falls off smoothly around every box, which absorbs pure
pursuit's corner cutting.

Switch to `feedback_lin` for a layout with gaps much tighter than the simulated ones. This is a
simulator result. Repeat it on the real robot once it drives (E3): the same course with each
controller, a few runs each, recorded so they can be replayed.
