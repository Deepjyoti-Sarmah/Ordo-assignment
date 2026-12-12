# Spatial data from a worn camera: write-up

Every number here was produced and checked in this repository. Methods and full tables are in the linked docs.

**Data.** Ordo's three supermarket walks (mono 1280×720, plus global- and rolling-shutter side-by-side stereo; fisheye, 30 fps, no IMU or calibration). A public iPhone LiDAR walk with ARKit poses. Bonn RGB-D: one room before and after a box is placed, with mocap poses and a Leica laser scan. Two LaMAR HoloLens 2 head-worn sessions. My phone clips and Ordo's footage stay out of the repository.

## 1. What worked, what broke, and why

**Monocular phone video broke.** COLMAP registered 14 of 47 sampled frames on my best phone clip and 2 on each of the other three. Short baselines at walking pace, turns that rotate without translating, motion blur and blank walls starved it.

**Ordo's walks worked as one joint SfM model.** Fisheye COLMAP on frames sampled at 3 Hz registered all 2,173 images from the three walks into one model at 1.17 px mean reprojection error, so the walks share one frame. Path lengths agree within 8%. With each stereo pair held to one left-to-right pose, the global-shutter pair fuses 3.56 M dense points. The map has no metric scale until Ordo gives the stereo baseline; `ordo sfm --baseline-m` then rescales it in about 17 minutes without re-mapping. Loop drift is unmeasured: no walk's last frames match its first well enough to show it returned to the start. ([Ordo walks](../capture/ordo-walk-sfm.md))

**Sensor depth with VIO poses worked.** On the LiDAR walk, depth back-projected through ARKit poses fuses into 1.49 M coloured points at 1 cm in 19 s on a laptop CPU. A wall fitted in one frame matches frames 16 and 29 cm away to 0.34 and 0.77 cm at p90, and the fitted floor is 0.41° off ARKit's up axis. ([dense map](../validation/dense-map.md))

**A timing trap.** The sample's MP4 hides its first frame behind an edit list, so a default decode puts every colour one frame late. I decode raw samples and check pairing with an image test (offset 0 won in 61 of 68 frames); colour is applied only when it passes.

**Video-estimated depth is too coarse.** Depth Anything V2, scale-fitted to the AR poses, is 38 cm (17%) off LiDAR at the median.

**Accuracy against a laser scan.** With no tape access to Ordo's store, I used Bonn's Leica scan, with thresholds fixed before the run. The box walk scores 1.68 cm median and 5.66 cm p90, passing the 3 / 8 cm gates; the static walk scores 3.08 / 11.54 cm and fails. One 5.29 m corner-to-corner distance comes out 14.4 cm (2.7%) short, a cause I have not isolated. The brief asks for three distances; I could match only one pair of corners between map and scan, and none on Ordo's unscaled map. ([Bonn run](../validation/bonn-run.md))

**Drift.** A 121.6 m LaMAR walk ends 6.4 cm from its start, but nothing confirms the wearer returned to the same spot, so I don't call that drift. The other session's tracking split into 74 pieces. The fix is loop closure within a walk and registering each walk to the site map instead of chaining walks.

**Objects.** Detections are back-projected through depth and pose, merged across frames when they share a class within 0.5 m (unless both appear in one frame), and dropped if seen in only one frame. The LiDAR walk gives 32 instances in 11 classes; review found one error, a tall cabinet labelled "refrigerator". On Ordo's mono walk an open-vocabulary detector with a store vocabulary gives 84 instances: 77 shelf sections, 3 baskets, 2 fridges or freezers, a cart and a fire extinguisher. The stereo walks' left views give fewer: 50 (global shutter) and 41 (rolling shutter), almost all shelf sections. ([objects](../objects.md))

**Change.** On Bonn, the first version flagged only the person carrying the box. After two fixes (comparing floor-level points with bare floor seen beneath them, and labelling voxels a walk later saw through as transient), the person is transient and the box is its own cluster. At 54 voxels it is still below the 57-voxel noise level from a walk compared with itself, so it isn't claimed. I redesigned the method after seeing Bonn, so Bonn is not a blind test. ([change](../validation/change.md))

On Ordo's walks the cloud comparison failed. The walks share a frame, but their clouds differ 20× in density (168 k sparse mono points against 3.56 M dense stereo points), so most "appeared" voxels are places only the denser cloud reached; the largest cluster spans 18 m. Even the two dense stereo walks give 37 clusters above noise. I report none of them: a cloud diff needs walks reconstructed the same way. Object-level change ran next, after I stopped gating overlap fitness under a shared frame (a rule changed after seeing this result). It matched 15–21 shelf sections per walk pair, and every match is "moved", by 18 cm to 1.9 m nominal; none is unchanged. A "shelf section" box is an arbitrary slice of continuous shelving, so each walk slices it differently. These are detection artefacts, and I claim no change in Ordo's store. The videos carry no recording time, so I can't say whether the store changed between walks.

## 2. Hardware feedback

1. **Record IMU and calibration with the video.** Without them, gravity, scale and the fisheye model all had to be estimated.
2. **Stamp frames at mid-exposure on the IMU clock.** A one-frame offset at walking pace is 3–7 cm.
3. **Track with the global-shutter pair.** Both pairs register every frame, but rolling shutter is worse on every stereo measure: 1.73 against 1.17 px reprojection error with one left-to-right pose per pair, 3× the per-frame baseline scatter, 10× the rotation scatter, 5× worse rectified rows (2.88 against 0.53 px), and a dense cloud a third the size. Its halves are also toed in 7.9° with a ~19 px vertical offset, against 1.2° and ~6 px. A constant time offset doesn't explain the scatter; shutter skew or unsynchronised exposure is likely but unconfirmed.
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

Metric accuracy is verified only on public data, with one checked distance rather than three. Ordo's map is in arbitrary units until the stereo baseline is known, and neither the cloud nor the object change comparison gave a usable result on Ordo's walks. Person blur in map clouds is opt-in (`--blur-people`). No blurred output, detection or change has had independent human review beyond my spot checks.
