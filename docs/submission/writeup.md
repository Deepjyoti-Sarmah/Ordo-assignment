# Spatial data from a worn camera: write-up

Every number here was produced and checked in this repository; `[PENDING]` marks results still running. The method and full tables for each result are in the linked docs.

**Data.**
- Ordo's three supermarket walks: mono 1280×720 plus global- and rolling-shutter side-by-side stereo, fisheye, 30 fps, no IMU or calibration.
- A public iPhone LiDAR walk (Stray Scanner sample, ARKit poses).
- Bonn RGB-D: two walks of one room before and after a box is placed, with mocap poses and a Leica laser scan.
- Two LaMAR HoloLens 2 head-worn sessions.

My own phone clips and Ordo's footage stay out of the repository.

## 1. What worked, what broke, and why

**Monocular phone video broke.** COLMAP registered 14 of 47 sampled frames on my best phone clip, all in its first 10 s, and 2 frames on each of the other three. Matching found verified inliers inside every clip but never a chain covering the route. Short baselines at walking pace, turns that rotate without translating, motion blur, and blank walls all starve SfM. Even a complete model would have had no metric scale.

**Sensor depth with VIO poses worked.** On the LiDAR walk, depth back-projected through ARKit poses with no refinement fuses into 1.49 M coloured points at 1 cm voxels. That took 19 s on a laptop CPU. A wall fitted in one frame matches two other frames 16 cm and 29 cm away to 0.34 and 0.77 cm at p90. The fitted floor is 0.41° off ARKit's up axis, and the top-down plan uses the fitted floor. The cross-view gate still says `inconclusive`: its second check needs a feature visible in all three views, and that wall has none. ([dense map](../validation/dense-map.md))

**A timing trap.** The sample's MP4 hides its first frame behind an edit list, so a default decode puts every colour one frame late. I decode raw samples and verify pairing by image test: offset 0 beat every offset from −3 to +3 in 61 of 68 frames. Colour is applied only when the test passes.

**Depth estimated from video is too coarse for measurement.** Depth Anything V2, scale-fitted to the AR poses, is 38 cm off LiDAR at the median, about 17%.

**Accuracy against a laser scan.** I had no tape access to Ordo's store, so I used Bonn's Leica scan, with thresholds fixed before the run. The box walk scores 1.68 cm median and 5.66 cm p90 against the laser, which passes the 3 / 8 cm gates. The static walk scores 3.08 / 11.54 cm and fails. A 5.29 m corner-to-corner distance comes out 14.4 cm (2.7%) short: the map is about 3% small, a cause I have not isolated. That is one checked distance; the brief asks for three, and I could only identify one pair of corners in both the map and the laser section. ([Bonn run](../validation/bonn-run.md)) `[PENDING: baseline-scaled check on Ordo's map]`

**Drift.** A 121.6 m LaMAR head-worn walk ends 6.4 cm from its start. Nothing independent confirms the wearer returned to the same spot, so I don't report that gap as drift. The other session shows the failure: the headset's tracking split into 74 pieces, the longest 7 s. The fixes are place recognition with loop closure inside a walk, and registering each new walk to the site map rather than chaining walks.

**Objects.** Detections are back-projected through depth and pose. They are merged across frames when they share a class and lie within 0.5 m, unless both appear in the same frame. Objects seen in only one frame are dropped. The LiDAR walk gives 32 instances in 11 classes. One error found on review: a tall cabinet labelled "refrigerator". `[PENDING: supermarket inventory]` ([objects](../objects.md))

**Change.** On Bonn, the first version flagged only the person carrying the box. After two fixes the person is labelled transient: a voxel its own walk later saw through. The box then appears as its own cluster within a few centimetres of where the depth frames place it. The fixes were to compare floor-level points against bare floor seen beneath them, and the transient label. At 54 voxels the box is still below the 57-voxel noise level measured on a walk compared with itself, so the report doesn't claim it. Registration also fails its overlap gate, with fitness 0.24 against 0.30. I redesigned the method after seeing the first Bonn result, so Bonn is no longer a blind test. ([change](../validation/change.md)) `[PENDING: supermarket walks]`

## 2. Hardware feedback

1. **Record IMU and calibration with the video.** Ordo's clips have neither, so their maps have no gravity, no metric scale and no fisheye model, and all three had to be estimated.
2. **Sync the shutter to the IMU.** Stamp each frame at mid-exposure on the IMU clock. A one-frame offset at walking pace is 3–7 cm of motion.
3. **Track with the global-shutter pair.** Rolling shutter bends edges during body turns. `[PENDING: GS vs RS registration counts from the supermarket run]`
4. **Publish the stereo baseline.** With it, the stereo pair gives metric scale for free and fixes the scale gap that monocular video can't.
5. **Cap exposure near 4 ms** and add gain or light. Blur at walking speed was a likely cause of my phone failures.
6. **Keep the wide fisheye**, but ship its calibration. It keeps features in view through aisle turns.
7. **Consider depth (ToF) for close range.** The LiDAR walk held sub-centimetre wall consistency where video alone produced no map.

## 3. Scale: 1,000 hours a week from 200 wearers

That is 108 M frames a week, about 5 hours per wearer.

**On the device:**
- VIO poses in real time.
- Keyframe selection at about 2 fps while moving and near zero while standing.
- Person and face blurring before anything is written.
- A quality log per session (tracking loss, blur, coverage).

Keyframing cuts upload about 15×, and no unblurred frame leaves the device.

**In the cloud:**
- Per session: dense fusion, detection and a drift report.
- Per site: place recognition against the site map, a cross-session pose graph, a running inventory, and change detection against the last known state.
- Weekly: a versioned dataset export, and human review of a sample of detections plus every reported change.

Cost scales with keyframes: about 7 M a week, roughly 40 GPU-hours of detection at 20 ms each. The largest cost is people reviewing detections and changes.

## 4. How this data trains models

- **Spatial model (3D detection, occupancy).** Inputs are posed RGB plus depth. Labels are the deduplicated 3D instances and the fused occupancy, projected into each frame through its pose, so one human label reaches every frame that saw the object. The objective is box regression, classification and occupancy cross-entropy.
- **World model (how a site changes).** Inputs are the map and inventory at visit *t* plus the walk at *t+1*. Labels are the classified changes. The objective is to predict state *t+1*. `not_observed` regions are masked from the loss, so the model never learns that unseen means gone.
- **VLA.** Inputs are egocentric video plus an instruction ("go to the fire extinguisher by the second door"). Labels are future camera poses and the target instance. The objective is behaviour cloning of the next waypoints plus a grounding loss on the target. Poses are free action labels for walking.

## Limitations

Metric accuracy is verified only on public data, with one checked distance rather than three. Person blur in map clouds is opt-in (`--blur-people`), and no blurred output has had independent review. Ordo's map is in arbitrary units until the stereo baseline is known. No detection or change has had independent human review beyond my spot checks.
