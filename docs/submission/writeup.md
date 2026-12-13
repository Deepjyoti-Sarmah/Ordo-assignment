# Spatial data from a worn camera: write-up

Every number was produced in this repository; the linked docs hold methods and full tables. Raw footage stays out of the repository.

## The problem, from first principles

To place anything from a video in 3D, every frame needs four things: where the camera was (pose), how far each pixel is (geometry), a frame shared with the other walks, and a scale in metres. Ordo's footage gives none of them directly. It is fisheye video at 30 fps with no IMU, no calibration and no depth. So each stage recovers one of the four, and I check each against something the pipeline didn't produce.

| Need | Ordo source | How I recover it | Checked against |
|---|---|---|---|
| Pose | video only | fisheye SfM (COLMAP), stereo rig held to one left-right pose | reprojection error; Bonn motion capture |
| Geometry | stereo pairs | dense stereo, fused in the shared frame | Bonn laser scan |
| Shared frame | three walks | one joint SfM model of all three | shelving anchors between walks |
| Scale | nothing | independent priors (no baseline was given) | priors agreeing with each other |

For ground truth I used public data: an iPhone LiDAR walk, Bonn RGB-D (a room before and after a box is placed, with motion capture and a laser scan) and two LaMAR HoloLens 2 sessions.

```mermaid
flowchart LR
  ordo[Ordo walks<br/>mono, GS, RS] --> sfm[ordo sfm<br/>joint fisheye model]
  pub[LiDAR, Bonn, LaMAR] --> conv[converters] --> map[ordo map<br/>depth + poses]
  sfm --> walk[(walk output<br/>ledger, cloud,<br/>trajectory, frames)]
  map --> walk
  walk --> objs[ordo objects]
  walk --> chg[ordo change]
  walk --> ds[dataset loader]
  objs --> view[viewer]
  objs --> chg
```

Every source ends in the same walk output, and its ledger declares its own frame and units ("+Z up, floor z = 0, units sfm"). Every later stage is written once.

## 1. What worked, what broke, and why

| Part | Result | Verdict |
|---|---|---|
| Reconstruction | 2,173 of 2,173 Ordo frames in one model, 1.17 px; GS cloud 3.56 M points | worked |
| Scale | ESTIMATED 1.78 m per map unit, 95% 1.54–2.05 | estimated |
| Accuracy | Bonn cloud vs laser: 1.68 cm median, 5.66 cm p90 | passes 3 / 8 cm gate |
| Distances | five map-vs-laser distances, two over 5 m: −2.1 and −7.6 cm | clean |
| Drift | RGB-D odometry vs mocap: 1.22 m off after 2.7 m | shows why loop closure matters |
| Objects | mono: 38 objects in 6 classes at confidence ≥ 0.25 (132 in 10 below that) | worked, unreviewed |
| Change | Bonn box found but below noise; Ordo: no change claimed | no usable result on Ordo |

**Monocular phone video broke.** COLMAP registered 14 of 47 frames on my best clip: short baselines, pure rotations, blur and blank walls.

**Ordo's walks worked as one joint model.** I sampled frames at 3 Hz, blurred people, and ran fisheye COLMAP on all three walks at once. Registering separate models failed (fitness 0.06); one joint model shares a frame by construction. ([Ordo walks](../capture/ordo-walk-sfm.md))

**Scale had to be estimated.** Ordo gave no stereo baseline, so I took independent clues: camera height, both rig baselines, shelf height and aisle width. They agree (χ² p = 0.33) on 1.78 m per map unit, 95% 1.54–2.05. Floor tiles were too faint to measure. The real baseline (`--baseline-m`) would replace this; the estimate predicts 8–11 cm. "Nominal" lengths below use 2.0 m per unit (1.4 m camera height), inside that interval. ([scale](../validation/scale.md))

**Sensor depth with VIO poses worked.** On the LiDAR walk, depth through ARKit poses fuses 1.49 M points in 19 s on a laptop CPU, with walls consistent to 0.77 cm p90. ([dense map](../validation/dense-map.md))

**Accuracy.** I couldn't tape-measure Ordo's store, so I used Bonn's laser scan, with gates fixed before the run; the static walk fails at 3.08 / 11.54 cm. For distances I picked plane and corner boxes from the laser alone, then measured the maps; the three shorter ones are within 4 cm. Refitting moved my earlier corner figure from −14.4 to −7.6 cm, so corners are good to about 6 cm. ([Bonn run](../validation/bonn-run.md), [distances](../validation/bonn-distances.md))

**Drift.** I tracked Bonn from RGB-D alone, with no loop closure, against motion capture. Where the camera truly returns within 30 cm of its start, the estimate says 1.55 m, because every frame-to-frame error accumulates. The LaMAR headset, which has an IMU, place recognition and global bundle adjustment, ends 6.4 cm from its start over 121.6 m. Loop drift on Ordo's walks is unmeasured: no walk provably returns to its start. ([drift](../validation/drift.md))

**Objects.** Detections are lifted into 3D, merged across frames within 0.5 m per class, and dropped if seen once. One physical shelf was being counted as 5–10 sections, so touching sections in a straight line merge into one run. The 38 confident mono objects are 29 shelf runs, 4 baskets, 2 fridges, a cart, a fire extinguisher and a beverage; most of the rest are weak, unreviewed beverage detections. I set the merge's straightness limit and the 0.25 cut after seeing real data. ([objects](../objects.md))

**Change.** A shared frame lets me compare walks directly. Shelving doesn't move, so its disagreement between walks measures the noise, and a movable object only counts as moved above three times that. On Bonn the person carrying the box is labelled transient and the box is its own cluster, but at 54 voxels it sits below the 57-voxel self-comparison noise, so I don't claim it. I redesigned the method after seeing Bonn, so Bonn is not a blind test. On Ordo's walks I claim no change. The same shelf disagrees between walks by 1.0 m median and 1.8 m p90 (nominal), so no move under about 5 m is detectable. ([change](../validation/change.md))

## 2. Hardware feedback

Measured on Ordo's footage ([hardware](../validation/hardware.md)); distances are nominal.

1. **Record IMU and calibration with the video.** The files hold only video and audio at a clean 30 fps, so gravity, scale and the fisheye model all had to be estimated.
2. **Stamp frames at mid-exposure on the IMU clock.** A one-frame offset costs 2.2 cm median at the measured walking speed.
3. **Track with the global-shutter pair.** Rolling-shutter cameras skew by 3.5–6.7 ms, global shutter not at all, and give 1.73 against 1.17 px reprojection and a third of the dense points.
4. **Publish the stereo baseline.** One number in metres gives the map its scale.
5. **Cap exposure near 4 ms**, adding gain or light. Blur tracks turning: 16% of mono frames turning at 30–60°/s are blurred, against 3.7% otherwise.
6. **Keep the wide fisheye, and ship its calibration.** 54% of global-shutter features fall outside a central 90° view.
7. **Consider ToF depth for close range.** The LiDAR walk held sub-centimetre walls where phone video gave no map.

## 3. Scale: 1,000 hours a week from 200 wearers

That is 108 M frames a week, about 5 hours per wearer.

- **On the device:** VIO poses, keyframes at about 2 fps while moving, person and face blur before anything is written, and a quality log.
- **In the cloud, per session:** dense fusion, detection and a drift report.
- **Per site:** place recognition, a cross-session pose graph, a running inventory and change detection.
- **Weekly:** a versioned dataset export, with human review.

Keyframing cuts upload about 15×, and no unblurred frame leaves the device. About 7 M keyframes a week is roughly 40 GPU-hours of detection at 20 ms each. Human review of sampled detections and every reported change is the largest cost.

## 4. How this data trains models

- **Spatial model (3D detection, occupancy).** Inputs: posed RGB and depth. Labels: 3D instances and occupancy projected into every frame that saw them, so one human label reaches many frames. Objective: box regression, classification, occupancy.
- **World model (how a site changes).** Inputs: map and inventory at visit *t* plus the walk at *t+1*. Labels: the classified changes. Objective: predict state *t+1*, masking `not_observed` regions so unseen never means gone.
- **VLA.** Inputs: egocentric video plus an instruction ("go to the fire extinguisher by the second door"). Labels: future camera poses and the target instance. Objective: behaviour cloning of waypoints plus grounding. Poses are free action labels.

## Limitations

Metric accuracy is verified only on public data. Ordo's map scale is estimated, and change detection gave no usable result on it. Person blur in map clouds is opt-in (`--blur-people`). Nothing has had independent human review.
