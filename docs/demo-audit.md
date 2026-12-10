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

**On a laptop.** Use a separate checkout of `reach`. Ask for one object, for example `Reachy, find the blue shoe` or `please go to the small green watering can`. The detector uses the description as a prompt. It accepts identifying modifiers and rejects alternatives, negation, multiple actions and relative descriptions such as `the cup next to the box`. Use a compact, stationary object with visible floor contact. For a physical run it also needs to intersect Ember's LiDAR scan plane.

```bash
git clone --branch reach https://github.com/MclarenTsang/eecs106a-final-proj.git eecs106a-reach
cd eecs106a-reach
git rev-parse --short HEAD
python -m pip install numpy pytest opencv-contrib-python pyyaml
python -m pytest -q src/eye_mission tests/test_mission_sim.py
```

Use Python 3.10–3.12 and download the OWLv2 model once while online. The model weights are about 620 MB. The inspector, simulator and ROS node load the same local safetensors model for offline inference. [OWLv2 model card](https://huggingface.co/google/owlv2-base-patch16-ensemble) · [Transformers OWLv2 documentation](https://huggingface.co/docs/transformers/v4.53.3/model_doc/owlv2)

```bash
python -m pip install -r requirements-open-vision.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/owlv2-base-patch16-ensemble', revision='cfd3195ba4ea9592eec887ded089f4c08eff231d', local_dir='runs/models/owlv2', allow_patterns=['*.json', 'merges.txt', 'model.safetensors'])"
HF_HUB_OFFLINE=1 python tools/inspect_open_target.py --text 'find the blue shoe' \
  --image floor-shoe.jpg --model-dir runs/models/owlv2 --annotate floor-shoe-boxes.png
```

The inspector prints raw confidence scores and `xyxy` boxes in the saved image's original pixels. A separate `colour_match` field checks evidence for common leading colours such as blue or red. With `--calibration frame.json`, it also gives a floor-contact estimate in metres and exits 1 if the frame is rejected. Supply the calibration and camera pose measured for that exact image. The JSON fields are `image_size` as `[width, height]` in pixels, `intrinsics` as the 3×3 OpenCV matrix, `distortion` as the OpenCV coefficient list (`[]` for a rectified image), `optical_to_world` as the 4×4 rigid transform from OpenCV optical axes to the arena world frame at capture, and `arena` as `[width, height]` in metres with floor at world `z=0`. An ordinary uncalibrated photo only supports box inspection.

Use the same calibrated image to rehearse the approach in the simulator’s 3 × 2 m Realistic layout. The simulator places a small LiDAR target at the estimated position and uses the Realistic layout’s own obstacle map.

```bash
HF_HUB_OFFLINE=1 python tools/rehearse_voice.py --text 'find the blue shoe' \
  --image floor-shoe.jpg --calibration frame.json --vision-model-dir runs/models/owlv2
```

For a saved spoken command, install the pinned audio dependencies and download the speech model while online. Then pass the WAV and the local speech model to the same rehearsal.

```bash
python -m pip install -r requirements-voice.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-tiny.en', revision='0d3d19a32d3338f10357c0889762bd8d64bbdeba', local_dir='runs/models/tiny.en')"
HF_HUB_OFFLINE=1 python tools/rehearse_voice.py --audio find-blue-shoe.wav \
  --speech-model-dir runs/models/tiny.en --image floor-shoe.jpg \
  --calibration frame.json --vision-model-dir runs/models/owlv2
```

On ROS 2 Humble, build and source the Reach checkout as above. Use a venv with access to the system ROS packages, or install the open-vision dependencies into the same Python environment used to start the node. On a CPU-only Linux station the PyTorch CPU wheels avoid downloading CUDA libraries. In a new terminal with the normal Humble and Reach setup files sourced, run:

```bash
python3 -m venv --system-site-packages runs/open-vision-venv
. runs/open-vision-venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install 'numpy<2' -r requirements-open-vision.txt
HF_HUB_OFFLINE=1 python -m eye_mission.rehearsal_node --ros-args \
  -p open_model_dir:="$PWD/runs/models/owlv2"
```

Send the recognized phrase to `/eye/voice_transcript` as before. The node publishes the same isolated `/eye/voice_goal`, `/eye/voice_head_cmd` and `/eye/voice_report` topics. If a command arrives while weights are loading, the node asks the operator to retry. It matches the image, intrinsics and optical pose by capture timestamp and runs one inference at a time without blocking the timer. Results from earlier missions or frames older than four seconds are discarded. Both entry points default to 640-pixel inference. The inspector's `--image-size` and the ROS parameter `open_image_size` also accept 480 and 960. On a six-thread CPU laptop, the two sample photos took about 1.0–1.1 s at 480 and 2.0–2.5 s at 640 after the weights loaded. One 960-pixel inference took 10.6 s. Measure capture-to-result latency in a parked ROS run before using open mode. `open_max_frame_age` accepts a value from 0.6 to 6.0 seconds for a static rehearsal. The scan still ends after 12 seconds without a usable result.

The ROS projection estimates floor contact from the bottom centre of the detected box. Its checks reject clipped, tiny, oversized, shallow-ray and out-of-arena candidates. Explicit common colours also need matching pixels in the box interior. Lighting, shadows and multicoloured objects can change this evidence. Overlapping boxes for one object are suppressed and two credible distinct matches end the request without an approach goal. The existing 0.30 m approach also has to leave 0.16 m of clearance from the projected box and arena edge. Bounding boxes provide a floor-contact approximation and can be wrong for elevated, occluded, reflected or unusually shaped objects. Check contact against a taped position and keep the planner and LiDAR confirmation in the loop. Open-vision image inspection and software projection checks are separate from the filmed robot acceptance below.

For the ROS software smoke, run `ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1 python3 tests/ros_voice_rehearsal_smoke.py` in the sourced Reach checkout. This injects a blue-shoe detection to check the asynchronous worker, isolated goal and LiDAR report. The optional `/eye/voice_sound_bearing` accepts an injected angle in radians. Hardware integration still needs a live microphone and sound bearing, exclusive head control, navigation goal routing and playback through Reachy.

During offline verification, the model found a blue shoe and a black backpack in saved product photos. The colour check rejected a high-scoring red-shoe prediction on a blue-shoe photo. With a test calibration, both the typed request and a synthesized WAV for “find the blue shoe” ran through the real model and finished 9 cm from the commanded approach point in simulation. The camera pose and LiDAR returns in that navigation test were simulated. [Test image dataset](https://huggingface.co/datasets/hgjun/fashion-product-images-small)

### Go to an object Reachy has already seen

The mission remembers what Reachy has seen. That covers tagged boxes from perception's `/eye/seen_objects`, named in `box_tags` (`20: {w: 0.17, h: 0.17, height: 0.09, name: red box}`), and anything an open-vision search located. A command naming one of them drives straight there, with no scan. The object's outline goes to the planner first, on `/eye/target_footprint`, so the planner avoids it even if the LiDAR passes over it. The goal is then the cheapest reachable spot beside the object on the planner's costmap (`eye_planning/approach.py`). The old rule stopped 0.30 m from the centre on the line toward the robot, which for a 30 × 15 cm box lies inside the blocked zone, so the robot reported "no route". A tagged target is confirmed by its tag still being in view, because the LiDAR passes over a 9 cm box.

```bash
ros2 launch eye_bringup sim.launch.py mission:=true            # simulator: boxes b1-b4
ros2 launch eye_bringup robot.launch.py mission:=true ...      # robot: the usual arguments
ros2 topic pub --once /eye/voice_transcript std_msgs/String "data: 'go to the red box'"
ros2 topic pub --once /eye/voice_transcript std_msgs/String "data: 'what have you seen'"
ros2 topic echo /eye/voice_report
```

With no `open_model_dir` the mission uses memory only and says "I have not seen the white shoe yet." for anything else. In the offline closed-loop test (`tests/test_go_to_object_sim.py`, Realistic layout plus a 30 × 15 cm box with its long side toward the robot) the robot stopped 3.6 cm from the chosen spot with no collision on seeds 0–2. Hardware has not been tried.

### Live camera and detection preview

The preview is the operator's search console: Reachy's live camera beside the latest OWLv2 detections, with the controls to find an object and send it to the base station. It talks to the operator port of the bridge, so start the bridge on the robot first and leave it running. It owns the camera and the head, so close any other Reachy camera client.

```bash
python bridge.py --mode follow        # on the robot; the head follows the TurtleBot's tags
```

From the laptop, open a plain tunnel to the bridge's operator port and leave its terminal open. Verify the SSH host key first.

```bash
ssh -N -L 127.0.0.1:18107:127.0.0.1:8107 pollen@reachy-mini
```

In a second terminal, run the detector and open the printed localhost address. If the image is dark, illuminate the object in the camera's field of view.

```bash
python -m pip install -r requirements-vision-preview.txt
HF_HUB_OFFLINE=1 python tools/preview_reachy_vision.py --model-dir runs/models/owlv2
```

Type an object description and press **Find**. In **Automatic** (the default) the head scans the room; in **Manual** you steer it with the four arrow buttons or the keyboard arrows (not while typing in the box). Either way the page locks on when the object is isolated on two still frames in a row, with exactly one credible match, then sends it to the bridge, which passes it to the base station and returns to following. In Automatic the head first goes back to where the object was seen and checks it there. **Back to following** ends a search at any time. The status line shows the bridge's mode, the search state and whether a base station is connected; if none is, the object is still sent but the TurtleBot will not move.

If the bridge is not running, use the old camera-only way instead. It shows the camera and detections only, and the search controls stay disabled with a note to start `bridge.py --mode follow`. Use the same detector command as above.

```bash
ssh -T -o ExitOnForwardFailure=yes -L 127.0.0.1:18107:127.0.0.1:8107 pollen@reachy-mini   '/venvs/apps_venv/bin/python -' < reachy_bridge/preview_stream.py
```

Both ends of the tunnel and the browser preview listen only on loopback. The detector runs on the laptop. The page can switch the head between following, scanning and manual aim and send the isolated object to the base station, still only over loopback and the SSH tunnel; it has no other navigation or motor controls.

**Acceptance and what to record**

| Where | Check | Passing evidence |
|---|---|---|
| Laptop microphone | Choose several demo objects and ask for each one five times with the speech model installed and networking off. Try an ambiguous request. | At least 4/5 correct per demo target. Log end-of-speech to recognition latency and the response to ambiguity. |
| Reachy parked | Clap at measured bearings, then trigger a spoken report. Record target and empty-arena frames under the demo lighting. | Direction within about 20°, audible speech from Reachy, each target within about 10 cm of its taped floor position, and no detections in empty frames. |
| Both robots | First park a real target in Ember’s scan plane and check its return. Then film the request, turn to the speaker, search, approach, range confirmation, final gaze and audible report. Rehearse one missing target or blocked route. | Aim 0.30 m beside the object, confirm range within about 0.10 m of expected, and save the bag and video for each attempt. The Reach criterion is **3/5 filmed end-to-end missions** after Realistic passes its run count. |

The project spec keeps Reach on its separate branch while the team films the navigation baseline. [Team spec](../SPEC.md) · [Audio](https://github.com/MclarenTsang/eecs106a-final-proj/issues/31) · [Target detection](https://github.com/MclarenTsang/eecs106a-final-proj/issues/32) · [Speech recognition](https://github.com/MclarenTsang/eecs106a-final-proj/issues/33) · [Mission](https://github.com/MclarenTsang/eecs106a-final-proj/issues/34)

## What is worth showing for an A+

1. **First choice, one extra box move.** Film a tagged box entering the old path while there is still room to stop. Place RViz beside the floor video. Show the old route, the new route, measured replan latency, clearance and final error. The audience can see sensing, planning and control in one event.
2. **Best return on one bag.** During a supervised run, briefly occlude Reachy's view for two seconds. Overlay camera-only, odometry-after-initialization and full EKF tracks through loss and reacquisition. Display errors against independent checkpoints. All three analyses can be done off-site.
3. **Measure what active tracking buys.** Repeat a route with the head fixed and tracking. Report the fraction of frames yielding a fix and the longest blind interval. Alternatively, change camera height at a fixed taped range and compare measured error with the projection prediction. The Reach section above covers the separate voice mission.

**Finish line.** The team's Floor bring-up guide targets at least 8/10 collision-free arrivals within 10 cm on each of two layouts and a clean video. The Realistic spec targets 9/10 on each of three layouts and about 5 cm checkpoint RMS, plus ablations and a height sweep. If hardware time runs out, publish the actual denominator, one failure analysis, the bag and a synchronized video. The final presentation and website should make clear which results came from each robot and which came from simulation. [Bring-up targets](setup.md) · [Project deliverables and tiers](../SPEC.md)
