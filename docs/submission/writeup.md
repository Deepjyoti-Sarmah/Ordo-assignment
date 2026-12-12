# Spatial data from a worn camera: write-up

Every number here was produced in this repository; methods and full tables are in the linked docs.

**Data.** Ordo's three supermarket walks (mono 1280×720, plus global- and rolling-shutter side-by-side stereo; fisheye, 30 fps, no IMU or calibration). A public iPhone LiDAR walk with ARKit poses. Bonn RGB-D: one room before and after a box is placed, with mocap poses and a Leica laser scan. Two LaMAR HoloLens 2 head-worn sessions. My phone clips and Ordo's footage stay out of the repository.

## 1. What worked, what broke, and why

**Monocular phone video broke.** COLMAP registered 14 of 47 sampled frames on my best phone clip and 2 on each of the other three. Short baselines at walking pace, turns that rotate without translating, motion blur and blank walls starved it.

**Ordo's walks worked as one joint SfM model.** Fisheye COLMAP on frames sampled at 3 Hz registered all 2,173 images from the three walks into one model at 1.17 px mean reprojection error, so the walks share one frame. With each stereo pair held to one left-to-right pose, the global-shutter pair fuses 3.56 M dense points. Without the stereo baseline the scale is estimated, not measured: camera height, both rig baselines, shelf height and aisle width agree (χ² p = 0.33) on 1.78 m per map unit, 95% 1.54–2.05. Walking speed disagreed (0.6 m/s implied) and was dropped as an outlier by a pull rule. The real baseline replaces all of this in 17 minutes (`--baseline-m`); the estimate predicts 8–11 cm for the global-shutter pair. Elsewhere "nominal" lengths use a 1.4 m camera height (2.0 m/unit), inside that interval. ([scale](../validation/scale.md)) Loop drift is unmeasured: no walk provably returns to its start. ([Ordo walks](../capture/ordo-walk-sfm.md))

**Sensor depth with VIO poses worked.** On the LiDAR walk, depth through ARKit poses fuses 1.49 M points at 1 cm in 19 s on a laptop CPU; a wall matches across frames to 0.77 cm p90. ([dense map](../validation/dense-map.md))

**Video-estimated depth is too coarse.** Depth Anything V2, scale-fitted to the AR poses, is 38 cm (17%) off LiDAR at the median.

**Accuracy against a laser scan.** With no tape access to Ordo's store, I used Bonn's Leica scan, with gates fixed before the run. The box walk scores 1.68 cm median and 5.66 cm p90, passing 3 / 8 cm; the static walk scores 3.08 / 11.54 cm and fails. For distances I fixed plane and corner boxes from the laser alone, then measured the maps. Five are clean: wall to wall 5.29 m (−2.1 cm), corner to corner 5.29 m (−7.6 cm), wall to cabinet 4.77 m (−3.7 cm), cabinet to wall 0.52 m (−3.1 cm), floor to desk 0.74 m (−0.8 cm). The two over 5 m combine both walks, which share the laser frame. Refitting moved my earlier corner figure from −14.4 to −7.6 cm, so corners are good to about 6 cm. ([Bonn run](../validation/bonn-run.md), [distances](../validation/bonn-distances.md))

**Drift.** I tracked Bonn from RGB-D alone (ORB, depth, PnP, no loop closure) against motion capture. On the box sequence the estimate ends 1.22 m off after a 2.7 m path; where the camera truly returns within 30 cm of its start, the estimate says 1.55 m. The static sequence tracked 4.6 s (18 cm drift), then lost the scene. The missing pieces are an IMU through visual dropouts, place recognition to close the loop, and global bundle adjustment. The LaMAR headset walk, which has all three, ends 6.4 cm from its start over 121.6 m. ([drift](../validation/drift.md))

**Objects.** Detections are back-projected through depth and pose, merged across frames within 0.5 m per class, and dropped if seen once. The LiDAR walk gives 32 instances in 11 classes, with one error found in review. On Ordo's mono walk an open-vocabulary store detector gives 84 instances: 77 shelf sections, 3 baskets, 2 fridges, a cart and a fire extinguisher; the stereo walks give 50 and 41. Merging sections that touch along a straight line gives 26 objects on mono (19 shelf runs), 16 and 10 on stereo, clearing 35 of 36 suspected duplicates. I added the straightness limit after the first merge chained most of the store into one run, and run boxes are loose. ([objects](../objects.md))

**Change.** On Bonn, the first version flagged only the person carrying the box. After two fixes, the person is labelled transient and the box is its own cluster. At 54 voxels it is still below the 57-voxel noise level from a walk compared with itself, so it isn't claimed. I redesigned the method after seeing Bonn, so Bonn is not a blind test. ([change](../validation/change.md))

On Ordo's walks I claim no change. The clouds differ 20× in density, so the cloud diff mostly finds where only the denser cloud reached. Using shelving as fixed anchors, the same shelf disagrees between walks by 1.0 m median and 1.8 m p90 (nominal), so no movable-object move under about 5 m is detectable. An earlier rule called 55 shelf sections "moved"; the anchor rule replaced it.

## 2. Hardware feedback

Measured on Ordo's footage ([hardware](../validation/hardware.md)); distances are nominal (1.4 m camera height).

1. **Record IMU and calibration with the video.** The files hold only H.264 video and AAC audio, a clean 30.000 fps with no dropped frames, so gravity, scale and the fisheye model all had to be estimated. The self-calibrated rolling-shutter fisheye isn't valid to the image edge: 270 observations there can't be projected.
2. **Stamp frames at mid-exposure on the IMU clock.** A one-frame offset at the measured walking speed costs 2.2 cm median, 3.1 cm p90, plus 1.1–1.4° of rotation at p90.
3. **Track with the global-shutter pair.** Rolling-shutter skew is measurable: 6.7 and 3.5 ms readout in the two rolling-shutter cameras and 3.7 ms on mono, against none for global shutter. The rolling-shutter pair also has 1.73 against 1.17 px reprojection, 5× worse rectified rows, a third of the dense points and 7.9° toe-in against 1.2°.
4. **Publish the stereo baseline.** It is 0.0517 map units on the global-shutter pair; one number in metres gives the map its scale.
5. **Cap exposure near 4 ms**, adding gain or light. Blur follows rotation, not walking speed: 16% of mono frames turning at 30–60°/s are blurred, against 3.7% otherwise. At the p90 turn rate, 4 ms smears 1.6 px; 16 ms smears 6.5 px.
6. **Keep the wide fisheye, and ship its calibration.** 54% of global-shutter feature observations fall outside a central 90° view, and 48% of its 3D points are never seen inside one.
7. **Consider ToF depth for close range.** The LiDAR walk held sub-centimetre wall consistency where phone video alone gave no map; Ordo's footage can't test this.

## 3. Scale: 1,000 hours a week from 200 wearers

That is 108 M frames a week, about 5 hours per wearer.

- **On the device:** VIO poses in real time; keyframes at about 2 fps while moving and near zero while standing; person and face blur before anything is written; a per-session quality log (tracking loss, blur, coverage). Keyframing cuts upload about 15×, and no unblurred frame leaves the device.
- **In the cloud, per session:** dense fusion, detection and a drift report.
- **Per site:** place recognition against the site map, a cross-session pose graph, a running inventory, and change detection against the last known state.
- **Weekly:** a versioned dataset export, with human review of sampled detections and every reported change.

About 7 M keyframes a week is roughly 40 GPU-hours of detection at 20 ms each. Human review is the largest cost.

## 4. How this data trains models

- **Spatial model (3D detection, occupancy).** Inputs: posed RGB plus depth. Labels: deduplicated 3D instances and fused occupancy, projected into every frame that saw them, so one human label reaches many frames. Objective: box regression, classification and occupancy cross-entropy.
- **World model (how a site changes).** Inputs: map and inventory at visit *t* plus the walk at *t+1*. Labels: the classified changes. Objective: predict state *t+1*, with `not_observed` regions masked from the loss so unseen never means gone.
- **VLA.** Inputs: egocentric video plus an instruction ("go to the fire extinguisher by the second door"). Labels: future camera poses and the target instance. Objective: behaviour cloning of next waypoints plus a grounding loss. Poses are free action labels for walking.

## Limitations

Metric accuracy is verified only on public data, against a laser scan rather than a tape. Ordo's map scale is estimated from priors, not measured, and change detection gave no usable result on it. Person blur in map clouds is opt-in (`--blur-people`). No blurred output, detection or change has had independent human review.
