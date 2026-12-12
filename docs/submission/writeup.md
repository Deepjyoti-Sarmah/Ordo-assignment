# Spatial data from a worn camera: write-up

> **Draft.** Lines marked `[PENDING: …]` wait on results that are still running or not yet captured. Every number without that mark was produced and checked in this repository.

## Data used

| Source | What it is | Used for |
|---|---|---|
| My phone, four clips (two walks × two attempts) | 1080p H.264, no depth, no logged poses | Part A attempt; the failure analysis below |
| Stray Scanner sample `8653a2142b` (public) | iPhone LiDAR walk: 412 frames at 15 fps, 1920×1440 RGB, 256×192 depth in mm, ARKit poses | Parts B, D, E and the pipeline itself |
| Ordo's worn-camera footage: three walks of one supermarket | Mono 1280×720 and side-by-side stereo (global and rolling shutter, 856×480 per eye), 30 fps, fisheye, no IMU or calibration | Parts A, B, D, E, F `[PENDING: results]` |
| Bonn RGB-D Dynamic (public) | Two handheld RGB-D walks of one room, before and after a box is placed; mocap poses; Leica laser scan | Part C accuracy against a laser reference; Part F test |
| LaMAR (public, CC BY-SA 4.0) | HoloLens 2 head-worn sessions, greyscale tracking cameras, ToF depth, device VIO | Head-worn tracking: what works and what breaks |

My own recordings and Ordo's footage stay private and are not in the repository. Public data and every derived file are rebuilt by the commands in the README.

## 1. What worked, what broke, and why

**Phone video with COLMAP broke.** I ran COLMAP (pycolmap 3.11.1, CPU) on the four phone clips, sampling one frame every 0.75–1 s. The best clip registered 14 of 47 sampled frames, all within its first 9.8 s. The other three registered 2 of 44, 2 of 48 and 2 of 52. Exhaustive matching also timed out, so I switched to sequential matching. Matching diagnostics found geometrically verified inliers inside every clip, but never a chain long enough to cover the route. Without a route there is no map, no scale and no way to compare the two walks.

Why: a phone camera at walking pace gives COLMAP short baselines, motion blur and rolling-shutter skew. It also gets large rotations with little translation every time the body turns. Plain walls and floors give it nothing to match. Monocular SfM has no metric scale in any case, so even a full reconstruction would have needed a tape measurement to fix scale. `[PENDING: confirm capture conditions with the walker: lighting, mount, walking speed]`

**LiDAR with VIO poses worked.** The Stray Scanner sample's depth comes from LiDAR and its poses from ARKit's visual-inertial odometry, so scale comes from the sensors rather than from a fit. Back-projecting depth with the recorded poses, without refining them, gives:

- **Cross-view consistency:** a wall fitted in frame `000220` alone. In frames 16 cm and 29 cm away (`000225`, `000230`), wall points lie 0.34 cm and 0.77 cm from that plane at p90. A second check needs a static feature identified in all three views. The wall is featureless, so that check is unmeasured and the report says `inconclusive` rather than `pass`.
- **Dense coloured map:** 206 of the 412 frames fused into 1.49 M coloured points at 1 cm voxels, keeping only voxels seen from at least 2 views (median 3, p90 8). Every frame has a pose. Runtime is 19.1 s on an Intel i5-12450H laptop CPU (12 threads, 15 GB RAM, no GPU).
- **Floor and top-down map:** a floor plane fitted by RANSAC lies 0.41° from ARKit's up axis. The plan view is projected onto that fitted floor, not onto an assumed axis.

**A timing trap.** The sample's MP4 has an edit list that hides its first video frame. A default decode returns 411 frames for 412 depth frames, so every colour lands one frame late. I decode the raw samples instead and verify the pairing with an image test: matching video frame k to depth frame k beat every offset from −3 to +3 in 61 of 68 test frames. The same check runs on every capture, and colour is applied only when it passes.

**Depth from video alone is too coarse.** For cameras without depth I estimated it per frame with Depth Anything V2 (metric indoor) and fitted its scale to points triangulated from the AR poses. Against the sample's LiDAR it is off by 38 cm median and 88 cm at p90, about 17%. Good enough for a rough map, not for measurement.

**Accuracy (Part C), against a laser scan, not a tape.** I could not tape-measure Ordo's store, so I used Bonn's Leica scan of a room as the reference, with thresholds fixed before running. Fused from mocap poses with no refinement:

| Walk | Median error | p90 | Gate (median / p90) |
|---|---|---|---|
| Box placed | 1.68 cm | 5.66 cm | pass (3.0 / 8.0 cm) |
| Static | 3.08 cm | 11.54 cm | fail |

One distance over 5 m, between two room corners each found as the meeting point of three fitted walls: 5.147 m on the map, 5.291 m on the laser, so 14.4 cm (2.7%) short. Both walls sit about 7 cm inside the laser walls, so the map is roughly 3% too small. The likely causes are unapplied lens distortion, depth bias, or the non-rigid marker transform Bonn publishes; I have not isolated which. `[PENDING: tape or baseline-scaled check on Ordo's map]`

**Loop drift.** A LaMAR head-worn walk of 121.6 m ends 6.4 cm from its start, and 3,716 of 3,725 frames have a pose. I can't call that drift, because nothing independently confirms the wearer returned to the same spot. The second LaMAR session shows the failure mode: the headset's tracking split into 74 separate pieces, and the longest lasts 7 s.

**Objects (Part E).** Detections are back-projected through depth and pose, then merged across frames when they are the same class and within 0.5 m. Two detections seen together in one frame are never merged, and objects seen in only one frame are dropped. On the LiDAR sample this gives 32 instances across 11 classes. My spot checks found two cups correctly kept apart and the sink correct. A "refrigerator" is actually a tall cabinet. `[PENDING: supermarket inventory with an open-vocabulary store detector]`

**Change (Part F).** I tested on Bonn, where a person carries in a box and leaves it on the floor. The noise level comes from a walk compared with itself: its biggest false change is 57 voxels (10 cm each), and it was fixed before each Bonn run.

The first run reported a single change, 0.27–1.36 m above the floor. That was the person, not the box. Two fixes followed. Points within 6 cm of each walk's floor are now compared against bare floor seen beneath them, rather than dropped as matching the other walk's floor. And a voxel is marked transient if its own walk later saw through it.

With those fixes the person is labelled transient, and the box appears as its own 54-voxel cluster. It sits 7–31 cm above the floor, and its front face is within a few centimetres of where the depth frames put it. Because 54 is under the 57-voxel noise level, the report does not claim it as a change. Registration fails its gate: the walks overlap too little, with fitness 0.24 against 0.30. ICP also wanted to move the second walk 61 cm, although both walks share one mocap frame, so I kept identity and flagged the result as suspicious. `[PENDING: supermarket walks]`

**Drift and how I'd fix it.** VIO drift grows with distance travelled and with yaw, because the IMU cannot observe yaw. The fixes are loop closure through place recognition on revisited spots (pose graph over keyframes), anchoring to fixed landmarks, and, between sessions, registering each new walk to the site map rather than chaining walks together.

## 2. Hardware feedback

1. **Hardware-sync the IMU to the shutter.** Stamp each frame at mid-exposure on the same clock as the IMU. The sample needed an image test to recover a one-frame offset, and at walking pace one frame is about 7 cm of motion.
2. **Use a global-shutter camera for tracking.** Rolling-shutter skew during body turns bends straight edges and corrupts feature geometry. A global-shutter tracking camera next to the rolling-shutter RGB camera is enough.
3. **Cap exposure, then add light or gain.** Motion blur was the main reason my phone frames failed to match. An exposure of 4 ms or less at walking speed keeps features sharp.
4. **Add depth.** A small ToF sensor or a stereo pair gives metric scale without a tape fit and covers low-texture surfaces. The LiDAR sample held sub-centimetre wall consistency where monocular video produced no map at all.
5. **Widen the field of view.** A calibrated 120–150° lens keeps tracking alive in narrow aisles and through turns, because more of the scene stays in view between frames.
6. **Mount at chest height, tilted 10–15° up.** The chest moves less than the head, so it blurs less and rotates less than a hand-held phone. The tilt keeps shelves and signage in frame rather than the floor.
7. **Run 30 fps for tracking** even if RGB is stored at a lower rate, so frame-to-frame motion stays small.

## 3. Scale: 1,000 hours a week from 200 wearers

1,000 hours at 30 fps is 108 M frames a week, about 5 hours per wearer.

**On the device:** VIO poses in real time; keyframe selection (around 2 fps when moving, near zero when standing still); face and person blurring before anything is written; compression; and a quality log per session (tracking loss, blur, coverage). Raw frames never leave the device unblurred, and keyframes cut the volume about 15× before upload.

**In the cloud, per session:** dense fusion from keyframes and depth, object detection, and a drift report. **Per site:** place recognition to register each session to the site map, a pose graph across sessions, a running object inventory, and change detection against the last known state. **Per week:** dataset export with versioned schemas, QA dashboards, and human review of a sample of detections and every reported change.

Costs scale with keyframes, not hours. At 2 fps that is about 7 M keyframes a week. A detector at 20 ms per frame needs roughly 40 GPU-hours a week, which is small next to storage and review. The expensive part is people: auditing detections and confirming changes.

## 4. Use: how this data trains models

- **Spatial model (3D detection and occupancy).** Inputs are posed RGB frames plus depth. Labels are the deduplicated 3D object instances and the fused occupancy grid, projected into each frame through the known pose. The objective is 3D box regression and classification plus occupancy cross-entropy. Pose-consistent labels let one human label propagate to every frame that saw the object.
- **World model (predicting how a site changes).** Inputs are the site map and inventory at visit *t* plus the walk at *t+1*. Labels are the classified changes (moved, added, missing). The objective is to predict the state at *t+1* from *t* and partial observations. Regions marked `not_observed` are masked out of the loss, so the model is not taught that unseen means gone.
- **VLA (vision-language-action).** Inputs are egocentric video plus an instruction such as "go to the fire extinguisher by the second door". Labels are the future camera poses from the trajectory and the target instance from the inventory. The objective is behaviour cloning of the next waypoints, plus a grounding loss on the target object. Poses act as free action labels for walking, and the inventory grounds the language.

## Limitations

Metric accuracy is verified only on public data (a LiDAR sample and Bonn's laser scan), not on Ordo's store. Ordo's footage has no IMU, calibration or stereo baseline, so its map is in arbitrary units until the baseline is known. My own phone footage failed to reconstruct, and the reasons above are what I would test first on Ordo's camera.
