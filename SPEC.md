# Project Spec: Reachy Mini as an Active External Eye for TurtleBot Navigation

EECS C106A Fall 2026 final project. Team: Mclaren, Hetvi, Sam, Inesh, Jaythan.
Written 2026-11-21. Demo 12/10–12/11. Website 12/18.

## 1. Pitch

A Reachy Mini sits at the edge of an arena and acts as the navigation system for a TurtleBot. Using one moving monocular camera, it localizes the robot, maps physical obstacles onto the floor plane, and actively turns its head to keep the robot in view. The TurtleBot fuses that global picture with its own wheel odometry and LiDAR, plans its own path, and drives it. In the top tier you tell Reachy what to find by voice, the TurtleBot goes there, and Reachy reports back.

Why this scores against the rubric:

| Rubric item | Where it shows up |
|---|---|
| Sensing | Monocular camera geometry, fiducial pose, ground-plane obstacle mapping, wheel odometry, LiDAR |
| Planning | Our own layered costmap, grid planner, replanning when obstacles move |
| Actuation | Unicycle tracking controller on the TurtleBot, plus Reachy's head and body tracking the robot |
| Design and understanding | Rigid-body transforms across a moving camera, EKF with delayed measurements, a predicted and then measured error-versus-height curve |
| Implementation and robustness | Success rates over repeated runs, ablations, camera-height sweep |
| Not an off-the-shelf chain | Estimator, costmap, planner, controller and simulator are written by us. Off-the-shelf pieces are limited to the tag detector, robot drivers and (top tier) the speech model |

No one can promise a letter grade. The tiers below are set so the realistic tier covers every rubric item with measured evidence, which is what an A-level project looks like for a five-person team.

## 2. Fixed facts

### Dates

| Date | What |
|---|---|
| Week of 11/30 | Check-In 2 with the TA: show progress with evidence |
| 12/4 | Last day ISG will help with kernel/driver issues |
| 12/10, 12/11 | Presentation and demo, 10 min + 3 min Q&A, all members present |
| 12/18 11:59pm | Website report with video links, plus peer evaluations |

The materials purchase deadline (11/20) has passed. Everything below uses paper, cardboard and what we already have.

### Hardware (verified 2026-11-21, corrects the meeting notes)

Reachy Mini Wireless:
- **One** RGB camera (Pi Camera Module 3 Wide), no depth, no stereo. The two "eyes" are cosmetic.
- Default stream 1280x720 at 30 fps; 1920x1080 at 30 fps is available. Effective view at 720p is roughly 75° x 47° (one user's calibration, f ≈ 828 px). Measure ours.
- The intrinsics shipped in the SDK are wrong for the Wireless model. We calibrate ourselves and lock autofocus.
- Head is a 6-DoF Stewart platform: pitch and roll ±40°, head yaw ±60°. Body yaw is about ±155–160°, **not** continuous 360°. Head-minus-body yaw is capped at 65°.
- Camera sits about 25 cm above Reachy's base.
- Onboard IMU, 4-mic array with direction-of-arrival, speaker.
- Python SDK `reachy-mini` (needs Python 3.11+). Frames arrive on a laptop as H.264 over WebRTC. Latency is undocumented. Head pose is readable but users report 2–3.5° of kinematic error.
- No official ROS 2 support.
- Campus Wi-Fi may block the device-to-device traffic it needs.

TurtleBot: dedicated unit with a LiDAR. The labs use TurtleBot3 on ROS 2 Humble, and the repo is built for that. Our unit does not run ROS 2 itself, so how ROS reaches it, its exact model and its velocity limits are still to be confirmed (see Open Items).

## 3. Decisions made

| Topic | Decision |
|---|---|
| Identity | Cooperative perception: Reachy is the global eye, the TurtleBot adds odometry and LiDAR |
| Camera placement | Height is an experimental parameter swept from floor (0 m) to 1.5 m. Table height is the default working setup |
| Robot localization | ArUco tags stuck on all four sides and the top of the TurtleBot, anchor tags on the floor defining the world frame, our own EKF fusing camera fixes with wheel odometry |
| Obstacles | Physical boxes detected by vision. Tagged boxes first, then tag-free |
| LiDAR | Fused with vision for both halves of SLAM: it builds the occupancy map alongside Reachy's view, and scan matching against that map gives the EKF a second position fix. An eye-only baseline is kept so each contribution can be measured |
| Planning and control | Written by us, organized like Nav2 (layered costmap, global planner, local controller, recovery behavior) |
| Demo | Probably recorded, still open. Plan keeps a live run possible |
| Working mode | Hardware only at Sam's place. Everyone else works remotely on logs, the simulator and Tailscale |
| Ownership | Mclaren: simulator and control. Other workstreams unassigned |
| Schedule | No hard gates. Dates in section 8 are targets |

## 4. Goal tiers

### Floor: a complete, reliable system (must have)

Reachy fixed at table height, head not moving, whole arena (about 2 m x 1.5 m) in one view.

- Camera calibrated; world frame from floor anchor tags.
- Robot pose from the tags on its body, fused with odometry in a basic EKF.
- Obstacles carry tags of known size; footprints go into an occupancy grid.
- A* on the inflated grid, pure-pursuit style controller, robot reaches a clicked goal.
- **Done when:** 8 of 10 runs reach the goal within 10 cm with no collision, on 2 obstacle layouts, and one clean run is on video.

### Realistic: the A target

Everything in Floor, plus:

1. **Active eye.** Arena wider than one camera view (about 3 m x 2 m, Reachy 0.5–1 m from the long edge). Reachy turns head and body to keep the robot in frame while the world frame stays locked through the floor anchors.
2. **EKF with delay compensation.** Camera measurements are applied at the time the frame was captured, not when it arrived. The robot keeps tracking its path through at least 2 s of occlusion or dropped video.
3. **Tag-free obstacle mapping.** Obstacles segmented against the floor, their ground-contact edge projected onto the floor plane, the unseen region behind each one marked unknown.
4. **Our own Nav2-style stack.** Layered costmap (vision layer, LiDAR map layer, inflation), global planner, tracking controller, stop-and-replan recovery.
5. **Replanning.** A box is moved into the path mid-run and the robot reroutes.
6. **Height sweep.** Same course at camera heights of roughly 0.25, 0.5, 1.0 and 1.5 m. Report localization error and success rate against height and compare with the prediction in section 6.2.
7. **Ablations.** Odometry only, camera only, full EKF; with and without the LiDAR layer.
8. **Fused visual and LiDAR SLAM.** The LiDAR builds a log-odds occupancy map using the fused pose, filling in the regions behind obstacles that Reachy cannot see. Scan matching against that map feeds the EKF, so the robot stays localized when Reachy's view is blocked. The mapping half is cheap and stays in this tier. The scan-matching half is the first thing to cut if time runs short.

**Done when:** 9 of 10 runs succeed on each of 3 layouts at table height; position error against taped ground-truth checkpoints is about 5 cm RMS or better (target, to be confirmed once we see real data); the height-sweep and ablation plots exist.

### Reach: the A+ target (voice-commanded find and report)

Everything in Realistic, plus:

1. A spoken command such as "find the red ball" is transcribed by an off-the-shelf speech model running on the laptop and parsed into a target.
2. Reachy turns toward the speaker using the mic array's direction-of-arrival, then scans the arena for the target.
3. The target is found from a small fixed set of objects and placed on the floor plane.
4. The TurtleBot plans through the obstacles to a pose beside it and confirms arrival with LiDAR range.
5. Reachy announces the result through its speaker and looks at the object.

Optional extras, only after 1–5 work: the TurtleBot explores behind obstacles Reachy cannot see past; a "not found" report when the object is absent.

**Done when:** 3 of 5 voice-commanded missions complete end to end on video. Speech and detection are kept as thin input and output layers; the navigation underneath is the Realistic stack unchanged.

**Rule for starting the Reach tier:** only once the Realistic tier is passing its run count. It must never be merged into the branch used for filming until it works.

## 5. Architecture

All computation runs on one laptop (the base station). The TurtleBot runs only its bring-up. Reachy runs only its stock daemon.

```
Reachy camera ──frames──▶ reachy_bridge ──▶ perception ──▶ robot pose fix ─┐
Reachy head  ◀─commands── reachy_bridge ◀── head_tracker ◀── EKF pose ◀────┤
                                            perception ──▶ obstacle grid ─┐│
TurtleBot /odom ───────────────────────────────────────────▶ EKF ◀────────┼┘
TurtleBot /scan ───────────────────────────────▶ costmap ◀────────────────┘
                                                 costmap ──▶ planner ──▶ controller ──▶ /cmd_vel
```

### Frames

`W` world (floor plane, z up, defined by the anchor tags), `C` camera, `H` Reachy head, `B` Reachy base, `R` TurtleBot base, `T` the set of tags on the TurtleBot.

- Camera pose in the world: `T_WC` from PnP on whichever anchor tags are visible.
- Robot pose: `T_WR = T_WC · T_CT · T_TR`, then reduced to planar `(x, y, θ)`.
- Fallback when no anchor is visible: `T_WC = T_WB · T_BH(q) · T_HC` using the SDK's head pose, with `T_WB` calibrated once. Less accurate, so anchors are placed so at least two are visible at every head angle.

### Interfaces (agree on these by 11/23, then freeze)

| Topic | Type | Producer | Consumer |
|---|---|---|---|
| `/eye/robot_fix` | PoseWithCovarianceStamped, stamped with capture time | perception | EKF |
| `/eye/camera_pose` | PoseStamped | perception | head tracker, logging |
| `/eye/obstacle_grid` | OccupancyGrid in `W` | perception | costmap |
| `/odom`, `/scan` | standard | TurtleBot or simulator | EKF, costmap |
| `/state` | Odometry in `W` | EKF | everyone |
| `/costmap` | OccupancyGrid | costmap | planner, controller |
| `/plan` | Path | planner | controller |
| `/cmd_vel` | Twist | controller | TurtleBot or simulator |
| `/goal` | PoseStamped | UI click or voice node | planner |

The simulator publishes the same topics as the real hardware, so every node runs unchanged against either.

## 6. Technical design

### 6.1 Perception

- Calibrate intrinsics and distortion at the exact stream mode used, with the Charuco tool that ships in the SDK. Lock lens focus first.
- Anchor map: tape anchors around the arena, pan the head across them once, chain the tags seen together to build a table of anchor poses in `W`.
- Tags on all four sides of the TurtleBot plus one on top, each on a flat stiff card and as large as the body allows. Keep them below the LiDAR's scan plane so they do not block it. Measure each tag's pose relative to the robot base once, then solve a single PnP over the corners of every visible tag, which is more accurate than using one tag at a time.
- At 720p a 10 cm tag is only about 28 px wide at 3 m. The robot's sides limit tag size, so use the 1080p stream and keep the arena within about 3 m of Reachy.
- Measurement covariance grows with distance and with how obliquely the tag is seen, so the EKF trusts close, face-on fixes more.
- Tag-free obstacles: build a floor appearance model from the empty arena, mask what is not floor, take each blob's lowest boundary as its ground-contact edge, and project that edge to `W` through the floor homography. Cells behind the edge along the viewing ray are unknown.

### 6.2 Why camera height matters (the prediction we test)

For a ground point at horizontal distance `d` seen from height `h`, one pixel of image error moves the projected point by roughly

```
δd ≈ (d² + h²) / (h · f)        f = focal length in pixels
```

At `d = 2 m`, `f ≈ 828`: about 0.6 cm per pixel from 1.0 m, about 2 cm per pixel from 0.25 m. Low cameras are several times worse and cast long unknown regions behind every obstacle. That is exactly where the LiDAR layer earns its place, and the height sweep measures both effects.

### 6.3 State estimation

- State `(x, y, θ)` in `W`. Predict with the unicycle model from wheel odometry at the odometry rate. Update with camera fixes.
- Video delay: measure it first (drive a step in velocity, cross-correlate odometry against camera-observed motion). Keep a short history of states and inputs; when a fix arrives, rewind to its capture time, apply it, replay forward.
- Reject outliers with a Mahalanobis gate. Wrap the heading innovation.
- Output `/state` at the control rate.

### 6.4 Active head tracking

- Aim point is the EKF's predicted robot position slightly ahead in time.
- Dead-band: the head moves only when the robot leaves the central region of the image, then holds still. This limits motion blur and motor heating, and keeps camera pose solves clean.
- Body yaw takes large turns, head yaw and pitch take small ones, respecting the 65° head-to-body limit and the ±155° body range. Commands sent at about 10 Hz.
- Place Reachy at the middle of a long edge so the arena fits inside its yaw range.

### 6.5 Costmap and planning

- Grid in `W`, 2.5 cm cells. Layers: vision obstacles, LiDAR hits transformed by `/state`, inflation by robot radius plus margin. Unknown cells cost more than free cells but are passable only if the LiDAR clears them.
- Global planner: A* with an 8-connected grid. Replan when the current path crosses a newly occupied cell. Upgrade to D* Lite only if replanning time becomes a problem.
- Smooth the path by shortcutting and resampling before handing it to the controller.

### 6.6 Control (Mclaren)

- Unicycle model. Start with pure pursuit; compare against feedback linearization about a point a distance `ε` ahead of the axle:

```
[v]   [  cos θ      sin θ   ] 
[ω] = [ -sin θ/ε   cos θ/ε ] · (ṗ_ref + K (p_ref − p))
```

- Saturate to the robot's velocity limits (a TurtleBot3 Burger is about 0.22 m/s; confirm for our unit). Slow down as path curvature and pose uncertainty rise.
- Local safety: scale speed with the nearest LiDAR range in the direction of travel, full stop inside a hard radius, then request a replan.
- Recovery: stop, rotate in place to give Reachy a clean view of a tag, replan.

### 6.7 Simulator (Mclaren)

A small 2D kinematic simulator in Python rather than Gazebo, so four remote teammates on mixed laptops can run it in minutes.

- Unicycle with wheel slip noise and odometry drift.
- Simulated camera fixes with configurable delay, dropout, a field-of-view cone and distance-dependent noise, so the head tracker and EKF can be tested.
- Ray-cast LiDAR against the obstacle grid.
- Obstacles can be moved mid-run. Same topics as the real robot.
- Replay mode: feed recorded logs from Sam's hardware through the same nodes.

### 6.8 Fused visual and LiDAR SLAM

Reachy's view gives a drift-free global pose but only where it can see. The LiDAR sees everything around the robot but has no global reference. Each covers the other's weakness.

- **Mapping.** One occupancy grid in `W`, updated in log-odds from two sources: Reachy's projected obstacle edges, and LiDAR rays cast from the fused pose (free along the ray, occupied at the hit). The LiDAR resolves the "unknown" cells behind obstacles.
- **Localization.** Three inputs to one EKF: wheel odometry for prediction, camera fixes, and a scan-match fix from aligning the current scan to the map with ICP. The scan-match covariance comes from the alignment residual, and a fix is rejected when too few points match.
- **Why not a SLAM package.** `slam_toolbox` would do this in an afternoon and earn little credit. Full graph SLAM with loop closure is not needed here because the camera already removes long-term drift. What we write is mapping with fused poses plus scan-to-map matching, which is small enough to finish and still our own.
- **Order of work.** Mapping first, since it only needs the existing pose estimate. Scan matching second, tested in the simulator and on recorded scans before it is allowed to feed the live EKF.

## 7. Workstreams

Five streams, one owner each. B, C and D are open: claim their GitHub issues. Each task is one issue.

**A. Hardware, networking, integration (Mclaren, with Sam helping on the arena, tags and filming)**
- TurtleBot Wi-Fi, static IP, Tailscale for the team; Reachy onboarding on the same network.
- Confirm TurtleBot model, ROS 2 distro, velocity limits. Report to the team.
- `reachy_bridge`: SDK client that publishes frames and head pose and accepts head commands.
- First data drop: camera video plus `/odom` and `/scan` while teleoperating, shared with everyone.
- Print the calibration board, anchors and robot tags; stick the tags on the TurtleBot and measure where each one sits. Tell David first, since any change to the robot needs ESG approval.
- Build the arena, measure ground-truth checkpoints with tape, log battery life.
- Launch files and the one-command bring-up.

**B. Perception (unassigned)**
- Intrinsics calibration, focus lock, stream mode choice.
- Anchor map and camera pose solve.
- Multi-tag robot pose with covariance.
- Tagged-obstacle grid, then tag-free segmentation and floor projection.
- Reach tier: target object detection.

**C. State estimation and active tracking (unassigned)**
- Video delay measurement.
- EKF with delayed-measurement handling and outlier gating.
- Head tracker with dead-band and joint limits.
- Scan-to-map ICP as a second EKF measurement (after the items above work).
- Ablation runs: odometry only, camera only, fused.

**D. Costmap and planning (unassigned)**
- Layered costmap, including the log-odds LiDAR map built from the fused pose.
- A*, replanning trigger, path smoothing.
- Goal interface (click on a map view).
- Reach tier: voice command parsing, mission state machine, spoken report.

**E. Simulator and control (Mclaren)**
- Simulator and log replay, delivered first because it unblocks C and D.
- Tracking controller, velocity limits, LiDAR speed scaling and stop, recovery behavior.
- Controller comparison (pure pursuit against feedback linearization) for the report.

**Shared by everyone**
- Photos and video at every stage, from day one.
- Evaluation runs, plots, slides, website. Name one person as editor for the website and one for the presentation by 11/30.

## 8. Target schedule (movable, except the bold dates)

| When | Target |
|---|---|
| Sat 11/21 – Tue 11/24 | Robots on the network, Tailscale up, first data drop shared. Repo, interfaces and simulator v0 in place. Send the direction summary (section 11) to David and Purva |
| Wed 11/25 – Sun 11/29 | Everyone develops against logs and simulator. Calibration, tag pose, EKF, planner, controller each working in isolation. First closed-loop drive on hardware with the fixed camera |
| **Week of 11/30** | **Check-In 2.** Bring a Floor-tier video and simulator runs of the Realistic tier. Active tracking, delay-compensated EKF and tag-free obstacles move onto hardware |
| About Fri 12/4 | Realistic tier integrated. Start repeated runs. Reach tier begins only if these are passing |
| About Sun 12/6 | Stop adding features to the filming branch. First full recorded demo in the can |
| Mon 12/7 – Wed 12/9 | Height sweep, ablations, final filming, slides, one rehearsal |
| **Thu 12/10, Fri 12/11** | **Presentation and demo** |
| 12/12 – **12/18** | **Website** and peer evaluations |

## 9. Evaluation plan

- **Ground truth:** taped checkpoints on the floor at measured positions; the robot is driven or commanded onto them.
- **Localization:** RMS position and heading error at checkpoints, for odometry only, camera only and fused.
- **Navigation:** success rate, time to goal, minimum obstacle clearance, over 10 runs per layout.
- **Occlusion:** block Reachy's view of the robot for 1, 2 and 4 s mid-run; report path deviation with and without scan matching.
- **Map agreement:** compare the vision-only map, the LiDAR-only map and the fused map against the taped obstacle positions.
- **Height sweep:** the above at four camera heights, plotted against the prediction in 6.2.
- **LiDAR layer:** success rate with and without it, especially at low camera heights.
- **Replanning:** time from obstacle placement to a new valid path.

## 10. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| SDK needs Python 3.11+, the TurtleBot's ROS 2 distro may use an older Python | Check on day one. If they clash, run `reachy_bridge` in its own environment and pass data to ROS over a local socket |
| Video delay, jitter or dropped WebRTC sessions | Delay-compensated EKF; odometry carries the robot through gaps; drive slower |
| Tags too small in the image at range | Largest tags the robot's sides allow, 1080p stream, multi-tag PnP, keep the arena within about 3 m of Reachy |
| Scan matching diverges and corrupts the pose | Gate it on residual and match count; it can be switched off without touching the rest of the EKF |
| Autofocus changes the intrinsics | Fix lens position before calibrating |
| Head kinematics too inaccurate for camera pose | Anchors always in view; kinematics only as a short bridge |
| Reachy motors overheat from constant tracking | Dead-band tracking, rest between runs |
| Only one site has hardware | Logs, replay and the simulator from day one; Tailscale |
| Unknown battery life on the 2200 mAh packs | Log run time in the first sessions; film early; never start a filming session on a partial charge |
| Tag-free obstacle detection is fragile under lighting changes | Tagged obstacles remain a working fallback for filming |
| Floor-level camera gives poor results | Expected and explained by 6.2. It is a finding for the report, not a failure |
| Reach tier eats polish time | It starts only after Realistic passes, and lives on its own branch |
| Live demo network problems | Recorded demo ready by about 12/6. For a live run, a private travel router and one rehearsal in the lab |

## 11. Open items

1. How ROS talks to the TurtleBot, and its model and velocity limits (Mclaren, issue A1). The repo assumes the labs' setup, TurtleBot3 on ROS 2 Humble, but our unit's Pi runs Ubuntu 20.04 with a staff `ember-api` package and no ROS 2.
2. Actual camera field of view and video delay at 720p and 1080p (Mclaren and perception owner).
3. Owners for workstreams B, C and D.
4. ESG approval from David to stick tags on the TurtleBot.
5. Live or recorded demo. If live, who brings a router.
6. Arena location and maximum size at Sam's place; whether a 1.5 m mount is safe there.
7. Direction sign-off. Suggested message to David and Purva:

> Our plan: Reachy Mini is a stationary, actively tracking external eye for the TurtleBot. With its single camera we localize the robot (tags on its body plus floor anchors), map physical obstacles onto the floor plane, and fuse that with wheel odometry in our own EKF. The TurtleBot's LiDAR is fused in for both mapping and scan-matched localization, and it runs a costmap, planner and controller we write ourselves. We will evaluate success rate, localization error, and how both change with camera height from floor level to 1.5 m. Stretch: a voice command to Reachy sends the TurtleBot to find an object and Reachy reports the result. Is this sufficient in complexity for a team of five?
