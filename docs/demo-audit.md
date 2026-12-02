# Reachy + TurtleBot | Demo guide and implementation audit

**December 1, 2026.** Start with Ember's supported driver, a measured calibration, and one filmed fixed-camera drive. Save the bag before changing the layout so teammates can evaluate the same run off-site.

**Grade assessment.** The design has the depth for an excellent EECS 106A project. An A+ claim today would be premature. Berkeley's published Spring 2026 policy requires sensing, planning and actuation on real hardware. The team set the Floor and Realistic thresholds below. The Fall 2026 letter-grade rubric was unavailable for this audit. [Course policy](https://pages.github.berkeley.edu/EECS-106/106a-sp26-site/policies/) · [Team spec](../SPEC.md)

[Commands by machine](#what-to-run-and-where) · [Robot verification checklist](#what-still-needs-the-robots) · [Software changes](#what-changed-in-software)

## What works, and which course skills it shows

| Component | What the team implemented | Course connection |
|---|---|---|
| Reachy and `reachy_bridge/` | SDK camera and head yaw, threaded JPEG transport, clock synchronization, ROS images and head-command relay | Sensor timing and ROS integration |
| `src/eye_perception/` | OpenCV ArUco/PnP, floor anchors, multi-tag robot pose with covariance, tagged and optional floor-colour obstacle mapping | Lab 4/7 fiducials, Lab 6 calibration, rigid transforms and perspective projection |
| `src/eye_estimation/` | Planar EKF with odometry prediction, delayed-fix replay and outlier gating. Scan-to-map ICP and predictive head tracking | SE(2) kinematics, Jacobians, uncertainty and active sensing |
| `src/eye_planning/` | Vision and LiDAR occupancy, footprint inflation, eight-connected A*, path smoothing and replanning | Configuration space, graph search and collision checking |
| `src/eye_control/` | Pure pursuit, Lab 8 point-offset feedback linearization, LiDAR speed scaling, command limits and reverse recovery | Nonholonomic motion, feedback and saturation |
| `src/eye_sim/`, `tools/`, `tests/`, `src/eye_bringup/` | Seven scenarios, calibration, bag replay, ablations, height sweeps, launches and RViz. Simulation supplies fixes and grids directly. Separate tests exercise the image pipeline. | Modelling, experimental controls and sim-to-real validation |

**Follow one goal.** Reachy pixels → anchored robot fix → EKF `/state`. Box footprints + LiDAR → costmap. RViz `/goal` + state + costmap → A* `/plan` → controller `/cmd_vel` → Ember driver → wheels. Wheel odometry and scans close the loop. Only Reachy's SDK server runs on Reachy. The navigation nodes run on the Ubuntu base station.

## What changed in software

**Rehearsal results.** In ROS 2 Humble, the Floor run finished **0.63 cm** from the requested goal and held zero velocity commands for the last five seconds. A late-starting recorder retained the goal, and state and map updates continued to the end. Replay matched 1,508 live states at **0.39 cm position RMS difference**. Across 366 matching map timestamps, **15.57% of cell values differed**. These differences compare two software executions. Physical accuracy still requires the taped checkpoints below.

The hardware launch also received matching **1280 × 720** colour images and camera calibration from a simulated Reachy TCP server. In the offline simulator, tracked Realistic, tracked Occlusion and Replan reached the goal on all nine runs with seeds 0–2. In Replan the moved box triggered a new path in **0.64–0.66 s**.

For issue #10, 100 paired synthetic trials with 1.5-pixel corner noise gave **4.57 mm** mean position error with two tags and **5.99 mm** with the largest single tag. The mean squared Mahalanobis error was **3.13**, close to the expected value of three for x, y and yaw. The trial used a known camera pose. Taped checkpoints must establish accuracy with the real mounts, lens and anchors.

| Original audit finding | Implemented behavior |
|---|---|
| First pan disconnected Reachy and the deployment copy omitted its protocol | The SDK adapter preserves the initial tilt and translation, applies bounded absolute yaw and keeps streaming. Copy the complete bridge directory using the command below. |
| Example calibration could silently start a real run | The robot launch requires an explicit tag layout and, with a Reachy host, an explicit camera file. A file path selects calibration. Only a taped test can establish its accuracy. |
| Partial scans cleared space behind the laser | Mapping respects scan angle, increment and coverage. It interpolates axle pose at scan time. Mapping, ICP and control accept the same measured laser offset. Replay preserves invalid beams and positive infinity distinctly. |
| A blocked cell between waypoints could be missed | Replanning inspects the cells crossed by each remaining path segment, including touched corners. An occupied final goal yields an empty path. A partial path retains the clicked goal and can extend as the frontier opens. |
| Stale queued data and prolonged camera loss could still command motion | Control checks source and receipt ages, the latest accepted camera capture and state uncertainty. It commands zero when it loses authority. Route commands are matched to the original clicked goal. |
| Replay could silently use the final click for an entire bag or compare commands without a goal | New bags preserve timed goals and recorded state and LiDAR maps. Replay can compare outputs at matching sensor stamps. Older recordings with a single stored goal remain readable. |

## What still needs the robots

| Order | Verify at the bench or on the floor | Evidence to save |
|---|---|---|
| 1 · Ember on a stand | Identify the installed staff API/version and supported driver command. Check wheel directions, footprint, laser-to-axle x/y/yaw, scan bounds, odometry/scan rates, network discovery and clock alignment. Remove commands and time the base's own watchdog. | Exact startup command and ROS domain, measured limits and stop within 0.5 s. If no suitable driver exists, its implementation still depends on obtaining the API. |
| 2 · Reachy, Ember parked | Lock focus at deployment resolution. Measure checkerboard, anchors, robot tags and boxes. Verify near/far taped range and axle pose. Check clock offset, frame age and buffering. Pan a few degrees both ways with the robot visible. | Camera RMS ≤1 px, range error ≤2%, stationary median position error about 5 cm; video showing retained tilt, anchors and continuing fixes. |
| 3 · Drive authority | On a supported stand, verify missing, delayed and interrupted scan/odometry stop the wheels. Check a brief camera occlusion and then one longer than 4 s. Tune uncertainty thresholds from real checkpoints. | Bag and stopwatch/video of stopping latency and distance. Defaults are 0.5 s for scan/state, 4 s since the last accepted camera capture, slowdown to stop across 5–15 cm position or 10–30° heading standard deviation. |
| 4 · Fixed-head Floor | Run a short measured goal, a blocked click and a moved box. Check RViz's box location and the measured final axle position. Count interventions and collisions. | Aim for ≥8/10 collision-free arrivals within 10 cm on each of two layouts. Save a clean video, bags, calibration files and timestamps for taped checkpoints. |
| 5 · Realistic tier | Compare fixed vs active head, tagged vs untagged obstacles, and full vs ablated estimates. Measure 1/2/4 s occlusions, replan latency and error at each actual camera height. | Target ≥9/10 on each of three layouts and ≈5 cm checkpoint RMS. Record failures and the number attempted. Simulator height curves are predictions; use physical checkpoints to test them. |

**GitHub, December 1.** The audit counted 33 open issues. The next dependencies are Ember (#2), Reachy (#3), arena/tags and the first data drop (#5–7), and closed-loop bring-up (#30). Sensor, planning, controller and evaluation tickets still need their stated acceptance evidence (#8–11, #13–17, #20, #22–24, #29, #35–37). Team/network and final deliverables are tracked in #4, #25–26, #28 and #38–39. The navigation changes were merged through PR #62. Voice/search/report (#31–34) is a separate extension on `reach`. [Open issues](https://github.com/MclarenTsang/eecs106a-final-proj/issues) · [Ember driver](https://github.com/MclarenTsang/eecs106a-final-proj/issues/2) · [Bring-up PR](https://github.com/MclarenTsang/eecs106a-final-proj/pull/62)

## What to run, and where

Run from the repo root. To rehearse the version in PR #62 on a fresh base station, run the following commands and save the printed revision with the bag. The Reachy copy in step 3 comes from this checkout.

```bash
git clone https://github.com/MclarenTsang/eecs106a-final-proj.git
cd eecs106a-final-proj
git fetch origin pull/62/head
git switch --detach FETCH_HEAD
git rev-parse HEAD
```

### 1. Any laptop · before hardware

In a Python 3.10+ environment, run:

```sh
python -m pip install numpy matplotlib pytest opencv-contrib-python pyyaml
python -m pytest -q
python tools/run_sim.py --scenario replan --seed 0 --plot replan.png
python tools/run_sim.py --scenario occlusion --tracker --seed 0
python tools/make_tags.py --out print-tags
python tools/make_checkerboard.py --out checkerboard.png
```

Print at actual size. Verify the 100 mm scale on the tags and measure the board square. Prepare two tagged-box layouts, tape axes/checkpoints, and bring a charged battery. Confirm tag mounting with the equipment owner.

The nominal Realistic, Replan, Occlusion and Stuck simulations place the camera at world **(1.50, −0.25, 1.80) m** and use the 0.25 m robot tag height. A stress test with a 0.75 m camera and a 0.10 m tag demonstrates a sustained blind spot and a watchdog stop. On hardware, measure the actual tag height and check visibility along the full path at the available camera height. Use the smaller fixed-head Floor layout first.

### 2. Ubuntu 22.04 base station · build and rehearse

Use Bash with Humble, colcon and initialized rosdep. Rehearse in a separate ROS domain.

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src reachy_bridge --ignore-src --rosdistro humble -y
colcon build --symlink-install
source install/setup.bash
ROS_DOMAIN_ID=73 ros2 launch eye_bringup sim.launch.py scenario:=floor
```

Expect `first fix`, `planned … points`, then `goal reached`. Press Ctrl+C. For hardware, source both setup files in **each terminal**, join the driver's ROS domain and use the same LAN.

For the automated arrival, stop and bag replay checks, run `ROS_DOMAIN_ID=73 bash tests/ros_navigation_smoke.sh` from the same sourced base-station shell after stopping the manual rehearsal.

### 3. Ember and Reachy · establish the two hardware connections

**Ember.** From the base station, these read-only checks help identify the installed driver:

```bash
ssh ember@ember 'cat /etc/os-release; command -v ros2; ls -d ~/ember*; dpkg -l "*ember*"; python3 -m pip show ember-api'
```

Start the staff-confirmed driver on its designated host. **Its startup command is the missing instruction for this unit.** On the base station, confirm a real `/cmd_vel` subscriber of type `geometry_msgs/msg/Twist`, changing odometry and fresh laser scans. The EKF accepts best-effort or reliable odometry. Check the publisher's offered QoS with `ros2 topic info /odom -v`. Use the driver's frame names to check odom → base → laser in TF. If these are missing, use this slot for camera calibration and footage.

```bash
ros2 topic info /cmd_vel -v
ros2 topic info /odom -v
ros2 topic info /scan -v
timeout 10 ros2 topic echo /odom nav_msgs/msg/Odometry --once --qos-reliability best_effort
timeout 10 ros2 topic echo /scan sensor_msgs/msg/LaserScan --once --field header --qos-reliability best_effort
```

**Reachy.** Start its stock daemon. From the base station, copy the complete bridge into a fresh deployment directory and start it in Reachy's SDK environment. Leave this terminal open.

```bash
DEPLOY=$(ssh pollen@reachy-mini 'mktemp -d')
scp -r reachy_bridge "pollen@reachy-mini:$DEPLOY/"
ssh -t pollen@reachy-mini "cd '$DEPLOY/reachy_bridge' && /venvs/apps_venv/bin/python bridge.py"
```

### 4. Base station · calibrate with the wheels stationary

Use a desktop terminal with OpenCV. Lock focus at deployment resolution. In the viewer press **s** for each of 20–40 board views covering the image corners and different tilts, then **q**. The server handles one client at a time. Quit the viewer before launching ROS.

```bash
mkdir -p runs/session
cp -n src/eye_perception/config/tags.yaml runs/session/tags.yaml
python3 reachy_bridge/view_camera.py reachy-mini --save-dir runs/session/board
python3 tools/calibrate_camera.py runs/session/board --cols 8 --rows 6 \
  --square 0.025 --out runs/session/camera.yaml
```

Replace 0.025 with the measured square side in metres. Aim for reprojection RMS ≤1 px. Edit `runs/session/tags.yaml` to the measured layout. Park the robot at a taped pose and briefly record frames. The example below uses (1.20, 0.80) m at yaw 1.57 rad. Substitute the actual measurements.

```bash
python3 reachy_bridge/view_camera.py reachy-mini --record runs/session/checkpoint
python3 tools/perception_check.py runs/session/checkpoint --camera runs/session/camera.yaml \
  --tags runs/session/tags.yaml --expect-pose 1.20 0.80 1.57 --annotate runs/session/overlays
```

Check the overlays and pose error (target ≈5 cm). In a separate capture with a measured lens-to-tag distance, use `--tag 10 --expect-range 2.0` for a tag 2.00 m from the lens (target 2%). Wrong scale points to print size or calibration. Wrong axes point to anchor yaw or robot tag mounting.

### 5. Base station · first physical goal

**Terminal A, navigation.** Fixed head, tagged boxes, 2 × 1.5 m arena. Substitute your dimensions. In Bash set `LASER_X`, `LASER_Y`, and `LASER_YAW` to the measured forward and left offsets in metres and counterclockwise yaw in radians. A centred, aligned laser has three zeroes. Set the same values for replay.

```bash
read -rp 'Measured laser x y yaw (metres, metres, radians): ' LASER_X LASER_Y LASER_YAW
printf '%s %s %s\n' "$LASER_X" "$LASER_Y" "$LASER_YAW" > runs/session/laser.txt
ros2 launch eye_bringup robot.launch.py reachy_host:=reachy-mini \
  camera_file:="$PWD/runs/session/camera.yaml" tags_file:="$PWD/runs/session/tags.yaml" \
  arena_width:=2.0 arena_height:=1.5 head_tracker:=false v_cruise:=0.08 rviz:=true \
  laser_x:="$LASER_X" laser_y:="$LASER_Y" laser_yaw:="$LASER_YAW"
```

**Terminal B, recorder.** Use a fresh bag name per trial. Wait for the goal subscription before clicking. Film the taped course. Add `/image_raw` for short perception captures.

```bash
ros2 bag record -o runs/session/floor01 /odom /scan /tf /tf_static /camera_info \
  /eye/head_yaw /eye/head_cmd /eye/camera_pose /eye/robot_fix /eye/obstacle_grid \
  /state /eye/last_absolute_fix /costmap /lidar_map /goal /plan /eye/plan_goal /replan_request /cmd_vel
```

**Terminal C, operator.** Confirm the robot stays still before a goal, the pose agrees with the tape, the scan aligns with a real box, the box appears on the map, and the controller is the sole velocity publisher.

```bash
ros2 topic info /cmd_vel -v
timeout 10 ros2 topic echo /eye/robot_fix --once --field pose.pose
timeout 10 ros2 topic echo /state --once --field pose.pose
timeout 10 ros2 topic echo /eye/last_absolute_fix --once
timeout 10 ros2 topic echo /costmap --once --field info
```

In RViz use **2D Goal Pose** in frame **world** and click a short, clear, measured goal. Keep a spotter at the base stop. Measure the final distance from the axle centre to the mark. For shutdown, stop the base if needed, Ctrl+C Terminal A, confirm the wheels are still, then Ctrl+C the recorder, stop the driver and close the Reachy server. If fixes vanish, check camera resolution and anchor visibility. If fixes arrive but state does not, check odometry QoS and timestamps.

For an active-head trial after the parked pan check, relaunch Terminal A with `head_tracker:=true` and the measured `reachy_pivot:=x,y`. For tag-free mapping add `floor_reference:=/absolute/path/to/floor-crop.png`. Introduce one change per run so you can identify which one altered the result.

### 6. After the slot · reuse the data

```bash
ros2 bag info runs/session/floor01
read -r LASER_X LASER_Y LASER_YAW < runs/session/laser.txt
python3 tools/bag_to_recording.py runs/session/floor01 runs/session/floor01.npz
for mode in full odom camera; do
  python3 tools/replay.py runs/session/floor01.npz --ekf-inputs "$mode" \
    --v-cruise 0.08 --laser "$LASER_X" "$LASER_Y" "$LASER_YAW" \
    --checkpoints runs/session/checkpoints.csv --plot "runs/session/$mode.png"
done
```

Prepare the CSV from tape and time-aligned video with columns `t,x,y` in seconds and metres. Zero is the first message retained by the converter. Confirm a nonzero `/goal` count for each one-goal bag or pass the measured `--goal X Y` to replay. Each mode uses the same physical trajectory. Score navigation success from the actual run.

## Reach extension · voice-commanded find and report

**On a laptop.** Use a separate checkout of `reach`. All **57 focused tests passed**, including ten seeded missions. The rehearsal detects a coloured object in a synthetic calibrated image, plans a goal 0.30 m beside it and checks simulated LiDAR returns toward it. With seed 0, the typed red-ball command finished **0.090 m** from the approach point and printed “I am at the red ball.” The CLI has no measured speaker bearing, so it goes directly to the scan state.

```bash
git clone --branch reach https://github.com/MclarenTsang/eecs106a-final-proj.git eecs106a-reach
cd eecs106a-reach
git rev-parse --short HEAD
python -m pip install numpy pytest opencv-contrib-python pyyaml
python -m pytest -q src/eye_mission tests/test_mission_sim.py
python tools/rehearse_voice.py --text "find the red ball" --seed 0
```

**Recorded speech on the same laptop.** In Python 3.12, install the pinned recognizer and audio decoder and download the model once while online. Save a short command recording as `find-red-ball.wav`, then run the last command offline. Four synthesized WAVs named the red ball, blue ball, red box and blue box. All four produced the correct report and finished **9.0–9.3 cm** from the approach point (seed 0). The recognizer transcribed “Reachy” as “Ricci” once and preserved the target name. Live microphone accuracy and physical speaker playback remain to be measured.

```bash
python -m pip install -r requirements-voice.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-tiny.en', revision='0d3d19a32d3338f10357c0889762bd8d64bbdeba', local_dir='models/tiny.en')"
HF_HUB_OFFLINE=1 python tools/rehearse_voice.py --audio find-red-ball.wav --model-dir models/tiny.en --seed 0
```

**ROS 2 Humble on the Ubuntu base station.** In the separate `reach` checkout, run the rosdep and colcon build commands from step 2, source `install/setup.bash`, then run:

```bash
ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1 python3 tests/ros_voice_rehearsal_smoke.py
```

This test uses synthetic ROS inputs and checks the isolated outputs `/eye/voice_goal`, `/eye/voice_head_cmd` and `/eye/voice_report`. The optional `/eye/voice_sound_bearing` takes an injected `std_msgs/Float64` angle in radians. Bringing this to the robots still requires a live microphone/bearing source, routing each goal to navigation, giving one node control of the head at a time, and sending the report to Reachy’s speaker.

**Acceptance and what to record**

| Where | Check | Passing evidence |
|---|---|---|
| Laptop microphone | Speak every supported target five times, with the speech model already installed and networking off. Try an ambiguous request. | At least 4/5 correct per target. Log end-of-speech to recognition latency and the response to ambiguity. |
| Reachy parked | Clap at measured bearings, then trigger a spoken report. Record target and empty-arena frames under the demo lighting. | Direction within about 20°, audible speech from Reachy, each target within about 10 cm of its taped floor position, and no detections in empty frames. |
| Both robots | First park a real target in Ember’s scan plane and check its return. Then film the request, turn to the speaker, search, approach, range confirmation, final gaze and audible report. Rehearse one missing target or blocked route. | Aim 0.30 m beside the object, confirm range within about 0.10 m of expected, and save the bag and video for each attempt. The Reach criterion is **3/5 filmed end-to-end missions** after Realistic passes its run count. |

The project spec keeps Reach on its separate branch while the team films the navigation baseline. [Team spec](../SPEC.md) · [Audio](https://github.com/MclarenTsang/eecs106a-final-proj/issues/31) · [Target detection](https://github.com/MclarenTsang/eecs106a-final-proj/issues/32) · [Speech recognition](https://github.com/MclarenTsang/eecs106a-final-proj/issues/33) · [Mission](https://github.com/MclarenTsang/eecs106a-final-proj/issues/34)

## What is worth showing for an A+

1. **First choice, one extra box move.** Film a tagged box entering the old path while there is still room to stop. Place RViz beside the floor video. Show the old route, the new route, measured replan latency, clearance and final error. The audience can see sensing, planning and control in one event.
2. **Best return on one bag.** During a supervised run, briefly occlude Reachy's view for two seconds. Overlay camera-only, odometry-after-initialization and full EKF tracks through loss and reacquisition. Display errors against independent checkpoints. All three analyses can be done off-site.
3. **Measure what active tracking buys.** Repeat a route with the head fixed and tracking. Report the fraction of frames yielding a fix and the longest blind interval. Alternatively, change camera height at a fixed taped range and compare measured error with the projection prediction. The Reach section above covers the separate voice mission.

**Finish line.** The team's Floor bring-up guide targets at least 8/10 collision-free arrivals within 10 cm on each of two layouts and a clean video. The Realistic spec targets 9/10 on each of three layouts and about 5 cm checkpoint RMS, plus ablations and a height sweep. If hardware time runs out, publish the actual denominator, one failure analysis, the bag and a synchronized video. The final presentation and website should make clear which results came from each robot and which came from simulation. [Bring-up targets](setup.md) · [Project deliverables and tiers](../SPEC.md)
