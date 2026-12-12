# Spatial data from a worn camera: write-up

Every number here was produced in this repository; methods and full tables are in the linked docs.

**Data.** Ordo's three supermarket walks (mono 1280×720, plus global- and rolling-shutter side-by-side stereo; fisheye, 30 fps, no IMU or calibration). A public iPhone LiDAR walk with ARKit poses. Bonn RGB-D: one room before and after a box is placed, with mocap poses and a Leica laser scan. Two LaMAR HoloLens 2 head-worn sessions. My phone clips and Ordo's footage stay out of the repository.

## 1. What worked, what broke, and why

**Monocular phone video broke.** COLMAP registered 14 of 47 sampled frames on my best phone clip and 2 on each of the other three. Short baselines at walking pace, turns that rotate without translating, motion blur and blank walls starved it.

**Ordo's walks worked as one joint SfM model.** Fisheye COLMAP on frames sampled at 3 Hz registered all 2,173 images from the three walks into one model at 1.17 px mean reprojection error, so the walks share one frame. With each stereo pair held to one left-to-right pose, the global-shutter pair fuses 3.56 M dense points. The map has no metric scale until Ordo gives the stereo baseline (`--baseline-m` rescales it in 17 minutes). Loop drift is unmeasured: no walk provably returns to its start. ([Ordo walks](../capture/ordo-walk-sfm.md))

**Sensor depth with VIO poses worked.** On the LiDAR walk, depth back-projected through ARKit poses fuses into 1.49 M coloured points at 1 cm in 19 s on a laptop CPU. A wall fitted in one frame matches frames 16 and 29 cm away to 0.34 and 0.77 cm at p90, and the fitted floor is 0.41° off ARKit's up axis. ([dense map](../validation/dense-map.md))

**A timing trap.** The sample's MP4 hides its first frame behind an edit list, so a default decode colours every frame from its neighbour. I decode raw samples and apply colour only after an image test confirms the pairing.

**Video-estimated depth is too coarse.** Depth Anything V2, scale-fitted to the AR poses, is 38 cm (17%) off LiDAR at the median.

**Accuracy against a laser scan.** With no tape access to Ordo's store, I used Bonn's Leica scan, with thresholds fixed before the run. The box walk's cloud scores 1.68 cm median and 5.66 cm p90 against the laser, passing the 3 / 8 cm gates; the static walk scores 3.08 / 11.54 cm and fails. For distances I fixed plane and corner boxes from the laser alone, then measured the maps. Five distances are clean: wall to wall 5.29 m (−2.1 cm), corner to corner 5.29 m (−7.6 cm), left wall to cabinet 4.77 m (−3.7 cm), cabinet to right wall 0.52 m (−3.1 cm) and floor to desk top 0.74 m (−0.8 cm). The two over 5 m span both walks, which share the laser frame; no single map covers the room. Two more desk-top distances are flagged because the laser box held two surfaces. Refitting changed my earlier corner-to-corner figure from −14.4 to −7.6 cm, so corner placement is uncertain by about 6 cm. None is measured on Ordo's unscaled map. ([Bonn run](../validation/bonn-run.md), [distances](../validation/bonn-distances.md))

**Drift.** To measure drift against ground truth, I tracked Bonn from RGB-D alone (ORB features, depth, PnP, no loop closure) and compared with motion capture. On the box sequence the estimate ends 1.22 m from the truth after a 2.7 m path (46%). Where the camera really returns within 30 cm of its start, the estimate says 1.55 m: every frame-to-frame error accumulates, and nothing pulls it back. On the static sequence tracking held 4.6 s (18 cm drift, 2.6 cm ATE), then lost the scene for good when fewer than 12 matched points had depth. The fixes are the ones this shows are missing: an IMU to carry motion through visual dropouts, place recognition to relocalise and close the loop, and a global bundle adjustment to spread the correction. The LaMAR headset walk, which has all three, ends 6.4 cm from its start over 121.6 m, though I can't confirm it returned to the same spot. ([drift](../validation/drift.md))

**Objects.** Detections are back-projected through depth and pose, merged across frames when they share a class within 0.5 m (unless both appear in one frame), and dropped if seen in only one frame. The LiDAR walk gives 32 instances in 11 classes; review found one error, a tall cabinet labelled "refrigerator". On Ordo's mono walk an open-vocabulary detector with a store vocabulary gives 84 instances: 77 shelf sections, 3 baskets, 2 fridges or freezers, a cart and a fire extinguisher. The stereo walks give 50 and 41, almost all shelf sections. One physical shelf run was being counted as several sections, so I merge same-class sections that touch along a straight line. That gives 26 objects on mono (19 shelf runs plus the same 7 others), 16 and 10 on the stereo walks, and clears 35 of 36 suspected duplicates. I set the straightness limit after seeing that without it the merge chained most of the store into one run, and the run boxes are loose because background points inflate each section. ([objects](../objects.md))

**Change.** On Bonn, the first version flagged only the person carrying the box. After two fixes, the person is labelled transient and the box is its own cluster. At 54 voxels it is still below the 57-voxel noise level from a walk compared with itself, so it isn't claimed. I redesigned the method after seeing Bonn, so Bonn is not a blind test. ([change](../validation/change.md))

On Ordo's walks I claim no change, and the data says why. The clouds differ 20× in density (168 k sparse mono points against 3.56 M dense stereo), so the cloud diff mostly finds where only the denser cloud reached. For objects, I use shelving as fixed anchors: the same shelf's position disagrees between walks by 1.0 m at the median and 1.8 m at p90 (nominal), because each walk slices continuous shelving differently. Movable objects are judged against three times that noise, so no move under about 5 m is detectable here; none is claimed, and every basket and cart is unmatched or unobserved. With no recording times I can't say whether the store changed. An earlier version called 55 shelf sections "moved"; the anchor rule replaced that.

## 2. Hardware feedback

1. **Record IMU and calibration with the video.** Without them, gravity, scale and the fisheye model all had to be estimated.
2. **Stamp frames at mid-exposure on the IMU clock.** A one-frame offset at walking pace is 3–7 cm.
3. **Track with the global-shutter pair.** Both pairs register every frame, but rolling shutter is worse on every stereo measure: 1.73 against 1.17 px reprojection error with one left-to-right pose per pair, 3× the per-frame baseline scatter, 10× the rotation scatter, 5× worse rectified rows (2.88 against 0.53 px), and a dense cloud a third the size. Its halves are also toed in 7.9°, against 1.2°. Shutter skew or unsynchronised exposure is likely but unconfirmed.
4. **Publish the stereo baseline.** It gives metric scale for free.
5. **Cap exposure near 4 ms** and add gain or light; blur at walking speed likely broke my phone runs.
6. **Keep the wide fisheye, and ship its calibration.** It keeps features in view through aisle turns.
7. **Consider ToF depth for close range.** The LiDAR walk held sub-centimetre wall consistency where video alone gave no map.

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

Metric accuracy is verified only on public data, against a laser scan rather than a tape. Ordo's map has no scale yet, and change detection gave no usable result on it. Person blur in map clouds is opt-in (`--blur-people`). No blurred output, detection or change has had independent human review.
