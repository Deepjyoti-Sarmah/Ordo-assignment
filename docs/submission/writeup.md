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

Where Ordo's data had no ground truth, I used public data that does: an iPhone LiDAR walk with ARKit poses, Bonn RGB-D (one room before and after a box is placed, with motion capture and a Leica laser scan) and two LaMAR HoloLens 2 head-worn sessions.

```mermaid
flowchart LR
  A[Ordo walks<br/>mono, GS, RS] --> S[ordo sfm<br/>joint fisheye model]
  B[LiDAR, Bonn, LaMAR] --> C[converters] --> M[ordo map<br/>depth + poses]
  S --> W[(walk output<br/>ledger, cloud,<br/>trajectory, frames)]
  M --> W
  W --> O[ordo objects]
  W --> X[ordo change]
  W --> D[dataset loader]
  O --> V[viewer]
  O --> X
```

Every source ends in the same walk output, and its ledger declares its own frame and units ("+Z up, floor z = 0, units sfm"). Objects, change detection, the dataset and the viewer are written once and read every source.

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

**Monocular phone video broke.** COLMAP registered 14 of 47 sampled frames on my best clip and 2 on the others: short baselines, pure rotations, blur and blank walls.

**Ordo's walks worked as one joint model.** I sampled frames at 3 Hz, blurred people, and ran fisheye COLMAP on all three walks at once. Separate models would have to be registered to each other later, and that registration failed (fitness 0.06). One joint model gives the walks a shared frame by construction. With each stereo pair held to one left-right pose, the global-shutter pair fuses 3.56 M dense points. ([Ordo walks](../capture/ordo-walk-sfm.md))

**Scale had to be estimated.** Ordo gave no stereo baseline, so I took independent clues: camera height, both rig baselines, shelf height and aisle width. They agree (χ² p = 0.33) on 1.78 m per map unit, 95% 1.54–2.05. Walking speed disagreed and was dropped by an outlier rule. The floor is tiled, but the grout was too faint to measure a pitch above noise. The real baseline would replace all of this in 17 minutes (`--baseline-m`); the estimate predicts 8–11 cm for the global-shutter pair. "Nominal" lengths below use 2.0 m per unit (1.4 m camera height), inside that interval. ([scale](../validation/scale.md))

**Sensor depth with VIO poses worked.** On the LiDAR walk, depth through ARKit poses fuses 1.49 M points at 1 cm in 19 s on a laptop CPU; a wall matches across frames to 0.77 cm p90. ([dense map](../validation/dense-map.md))

**Accuracy.** I couldn't tape-measure Ordo's store, so I used Bonn's laser scan and fixed the gates before the run. The box walk scores 1.68 cm median and 5.66 cm p90, passing 3 / 8 cm; the static walk scores 3.08 / 11.54 cm and fails. For distances I picked plane and corner boxes from the laser alone, then measured the maps: wall to wall 5.29 m (−2.1 cm), corner to corner 5.29 m (−7.6 cm), wall to cabinet 4.77 m (−3.7 cm), cabinet to wall 0.52 m (−3.1 cm), floor to desk 0.74 m (−0.8 cm). Refitting moved my earlier corner figure from −14.4 to −7.6 cm, so corners are good to about 6 cm. ([Bonn run](../validation/bonn-run.md), [distances](../validation/bonn-distances.md))

**Drift.** I tracked Bonn from RGB-D alone (ORB, depth, PnP, no loop closure) and compared with motion capture. Where the camera truly returns within 30 cm of its start, the estimate says 1.55 m, because every frame-to-frame error accumulates. The static sequence tracked 4.6 s (18 cm drift), then lost the scene. The LaMAR headset, which has an IMU, place recognition and global bundle adjustment, ends 6.4 cm from its start over 121.6 m. Loop drift on Ordo's walks is unmeasured: no walk provably returns to its start. ([drift](../validation/drift.md))

**Objects.** Each detection is lifted into 3D through the frame's pose and geometry, then merged across frames:

```mermaid
flowchart LR
  F[blurred frame] --> Det[open-vocab detector<br/>store words] --> L[lift to 3D<br/>pose + geometry]
  L --> Mg{same class<br/>within 0.5 m?}
  Mg -->|yes, not in one frame| One[one instance]
  Mg -->|seen once| Drop[dropped]
  One --> R{shelf sections<br/>in a straight line?}
  R -->|yes| Run[one shelf run]
  R -->|no| Inv[(inventory.json<br/>+ evidence frames)]
  Run --> Inv
```

One physical shelf was being counted as 5–10 sections, so touching sections in a straight line merge into one run. On mono that gives 38 objects at confidence ≥ 0.25 in 6 classes: 29 shelf runs, 4 baskets, 2 fridges, a cart, a fire extinguisher and a beverage. The stereo walks give 27 and 31. Below 0.25 sit 80 and 82 weak beverage detections on mono and global shutter, mostly seen twice and unreviewed. I set the merge's straightness limit and the 0.25 cut after seeing real data. The LiDAR walk gives 32 instances in 11 classes, with one error found in review. ([objects](../objects.md))

**Change.** A shared frame lets me compare walks directly. Shelving doesn't move, so its disagreement between walks measures the noise, and a movable object only counts as moved above three times that:

```mermaid
sequenceDiagram
  participant W1 as Walk 1
  participant W2 as Walk 2
  participant C as ordo change
  W1->>C: cloud, inventory, poses
  W2->>C: cloud, inventory, poses
  C->>C: check the shared frame (held-out residuals)
  C->>C: voxel diff, people marked transient
  C->>C: match shelving anchors, measure noise
  C->>C: movable object moved only if > 3 × noise
  C-->>W1: change_report.json (added, missing, moved, not observed)
```

On Bonn the first version flagged only the person carrying the box. After two fixes the person is labelled transient and the box is its own cluster, but at 54 voxels it sits below the 57-voxel self-comparison noise, so I don't claim it. I redesigned the method after seeing Bonn, so Bonn is not a blind test. On Ordo's walks I claim no change. The clouds differ 20× in density, and the same shelf disagrees between walks by 1.0 m median and 1.8 m p90 (nominal), so no move under about 5 m is detectable. An earlier rule called 55 shelf sections "moved"; the anchor rule removed them. ([change](../validation/change.md))

## 2. Hardware feedback

Measured on Ordo's footage ([hardware](../validation/hardware.md)); distances are nominal.

1. **Record IMU and calibration with the video.** The files hold only H.264 video and AAC audio, a clean 30.000 fps with no dropped frames, so gravity, scale and the fisheye model all had to be estimated. The self-calibrated rolling-shutter fisheye fails at the image edge.
2. **Stamp frames at mid-exposure on the IMU clock.** A one-frame offset at the measured walking speed costs 2.2 cm median, 3.1 cm p90, plus 1.1–1.4° of rotation at p90.
3. **Track with the global-shutter pair.** The rolling-shutter cameras show 6.7 and 3.5 ms readout skew, mono 3.7 ms, global shutter none. The rolling-shutter pair also has 1.73 against 1.17 px reprojection and a third of the dense points.
4. **Publish the stereo baseline.** It is 0.0517 map units on the global-shutter pair; one number in metres gives the map its scale.
5. **Cap exposure near 4 ms**, adding gain or light. Blur tracks turning speed: 16% of mono frames turning at 30–60°/s are blurred, against 3.7% otherwise. At the p90 turn rate, 4 ms smears 1.6 px and 16 ms smears 6.5 px.
6. **Keep the wide fisheye, and ship its calibration.** 54% of global-shutter feature observations fall outside a central 90° view, and 48% of its 3D points are never seen inside one.
7. **Consider ToF depth for close range.** The LiDAR walk held sub-centimetre walls where phone video gave no map; untested on Ordo's footage.

## 3. Scale: 1,000 hours a week from 200 wearers

That is 108 M frames a week, about 5 hours per wearer. The device sends the cloud only keyframes, poses and blurred images:

```mermaid
flowchart LR
  subgraph Device
    V[VIO poses] --> K[keyframes ~2 fps<br/>while moving] --> B[blur people<br/>before writing] --> Q[quality log]
  end
  subgraph Cloud per session
    Fu[dense fusion] --> De[detection] --> Dr[drift report]
  end
  subgraph Per site
    PR[place recognition] --> PG[cross-session pose graph] --> Inv[running inventory + change]
  end
  Q --> Fu
  Dr --> PR
  Inv --> E[weekly dataset export<br/>+ human review]
```

Keyframing cuts upload about 15×, and no unblurred frame leaves the device. About 7 M keyframes a week is roughly 40 GPU-hours of detection at 20 ms each. Human review of sampled detections and every reported change is the largest cost.

## 4. How this data trains models

- **Spatial model (3D detection, occupancy).** Inputs: posed RGB and depth. Labels: deduplicated 3D instances and occupancy, projected into every frame that saw them, so one human label reaches many frames. Objective: box regression, classification, occupancy cross-entropy.
- **World model (how a site changes).** Inputs: map and inventory at visit *t* plus the walk at *t+1*. Labels: the classified changes. Objective: predict state *t+1*, with `not_observed` regions masked from the loss so unseen never means gone.
- **VLA.** Inputs: egocentric video plus an instruction ("go to the fire extinguisher by the second door"). Labels: future camera poses and the target instance. Objective: behaviour cloning of next waypoints plus a grounding loss. Poses are free action labels for walking.

## Limitations

Metric accuracy is verified only on public data, against a laser scan rather than a tape. Ordo's map scale is estimated from priors, and change detection gave no usable result on it. Person blur in map clouds is opt-in (`--blur-people`). No blurred output, detection or change has had independent human review.
