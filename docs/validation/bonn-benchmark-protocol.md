# Bonn RGB-D benchmark protocol (B01)

This protocol checks our depth-to-world path (`ordo.projection.project_depth_to_world`) against an independent metric reference: the Leica BLK360 laser scan published with the [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/) (Palazzolo et al., IROS 2019). The depth sensor, pose source and reference are all independent of our capture. The reference method is `laser_scan`, never `tape`. See [public-reference.md](public-reference.md) for the PLY inventory tool and [bonn-observations.md](bonn-observations.md) for the timestamp ledger.

## What it proves and what it does not

If the gates pass, they show that our projection conventions (pinhole back-projection, optical axes, metre units, camera-to-world direction) turn an independent RGB-D sequence with external poses into geometry that matches a laser scan to the stated tolerance.

The protocol does **not** measure our own capture, the user's scene, ARKit/phone poses or depth, or our redaction and packaging. It does not replace the worn-capture tape checks in [scale.md](scale.md). A pass here is not a tape measurement of the user's scene. Bonn camera poses come from motion capture, so pose drift, which dominates error in a real walk, is not exercised. Measuring the laser cloud against itself evaluates nothing. Synthetic or analytic fixtures cannot pass this benchmark.

## Inputs and provenance

| Item | Value |
|---|---|
| Reference | `rgbd_bonn_groundtruth_1mm_section.zip` from `https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/`. Archive SHA-256 `1ce515267759537eb534ba14327f81e98a3459c7d956bd4b23a9964f69467d35`. Extracted PLY SHA-256 `1ef4751f492158bc0f0e813cfd2cb1a64d2123f300f50048befac976da61e50b`. 54,676,774 vertices (ASCII; `x y z red green blue scalar_Scalar_field`). Bounds in metres: min (-2.960, -1.971, -5.123), max (2.630, 3.332, -1.043). |
| Evaluated sequence | `rgbd_bonn_static_close_far.zip` (publisher lists 1.0 GB), SHA-256 `a9fa11127385728c167df64eae8dd36609f61c1cff4a3d9f2b9af79579677ce2`. This is one of the two static sequences; the other, `rgbd_bonn_static`, is 5.8 GB. |
| Pilot sequence | `rgbd_bonn_synchronous.zip`, SHA-256 `80fc209a7b2905cf3a6dbdafd563b6d3ffb59e23baed8c988c526a629ce53534`. It is dynamic, so it was used only for the pose-chain pilot below. |
| Retrieval | 2026-12-12, local copies under the git-ignored `data/external/bonn-rgbd/`. |
| Terms | The publisher page has no licence text; it asks users to cite the ReFusion paper. Terms status is **unknown**. Commit only code, digests and aggregate numbers. Never commit or publish the dataset, crops, fused clouds or renders. |

Record the archive digest, the extracted list-file digests and the retrieval date for the evaluated sequence before the first evaluation.

## Pinned constants (from the publisher page)

- **Depth.** TUM format: 16-bit PNG, `depth_m = value / 5000`, with 0 meaning invalid. The publisher states depth is already registered to RGB.
- **Intrinsics.** `fx = 542.822841`, `fy = 542.576870`, `cx = 315.593520`, `cy = 237.756098`. Distortion `d0..d4 = 0.039903, -0.099343, -0.000730, -0.000144, 0` is **not** applied, because our projection is a pure pinhole model. Report this as a known error source.
- **Poses.** `groundtruth.txt` rows are `t tx ty tz qx qy qz qw`. They are motion-capture *marker* poses written through a ROS axis swap, not camera poses. The publisher maps the sensor frame into the laser-model frame with `T_g = T_ROS⁻¹ · T_0 · T_ROS · T_m`. Per frame `i`, `camera_to_world_i = T_ROS⁻¹ · T_i · T_ROS · T_m`, where `T_ROS = [[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]]` and `T_m` is the publisher's calibrated 4×4 matrix (copy it from the page; do not retype it from memory).
- **`T_m` is not rigid.** The 3×3 block of the published values has singular values 1.05935, 1.05929 and 1.05924 (det 1.1886). It is therefore a rotation times an isotropic scale of about 1.059: applying it multiplies every depth by about 5.9%. The page does not explain this scale. It may compensate for a depth-sensor scale bias, or for a scale difference between the mocap and laser frames. Our `CameraToWorld` carries only a rotation, so run two variants and report both. **(a) publisher (primary, gated):** back-project with `project_depth_to_world` using an identity pose, so the output is camera-frame metres, then apply the full affine `camera_to_world_i`, as the publisher's evaluation does. The 1.059 factor is treated as part of the publisher's sensor calibration; we do not fit it. **(b) rigid (diagnostic, not gated):** replace the 3×3 block with its polar rotation (SVD `U·Vᵀ`), pass the result through `project_depth_to_world` as a `CameraToWorld`, and leave depth unscaled. The (a)−(b) difference shows how much the result depends on the unexplained factor. Report it, and never close it with a scale fit of our own.

## Fusion (observation only)

1. Build the timestamp ledger with `scripts/benchmark/bonn_observations.py --deadline-seconds 0.02`. For each depth frame, take the groundtruth row with the nearest timestamp and require `|Δt| ≤ 20 ms`. Record the maximum Δt. Do not interpolate poses.
2. Freeze the frame subset before evaluation: every 10th depth frame of the ledger, in ledger order.
3. Freeze the depth window at 0.3 m ≤ depth ≤ 4.0 m. Drop zero depths, as our projection does.
4. Project each frame with the pinned intrinsics and the per-frame pose, then concatenate. Do not refine poses or apply ICP between frames, TSDF fusion, outlier filtering beyond the depth window, or any scale correction. The fused cloud is a direct observation.

## Registration rule

The primary result uses **no registration**: the publisher's pose chain already places the fused cloud in the laser frame.

An optional secondary result may apply one rigid 6-DoF point-to-plane ICP (no scale). Its correspondences must come only from **registration regions** that are fixed before evaluation and disjoint from the evaluation regions. Define both sets as axis-aligned boxes in the laser frame and commit them in a split file with its SHA-256 before the first evaluation run. Suggested split: floor and the largest wall for registration; all other structure for evaluation. Endpoint pairs (below) must lie entirely inside evaluation regions. If a scale or similarity fit is ever used, the run is not a metric validation and must be labelled as such. Always report the registration delta (rotation in degrees, translation in cm) next to the unregistered result.

## Metrics

Compute all metrics on fused points inside the evaluation regions and inside the reference section bounds; the section covers only part of the room. Also report the fraction of fused points that fall inside the section bounds.

- **Cloud-to-reference distance:** Euclidean distance from each fused point to its nearest laser point, in cm. Report the median, the p90 and the percentage under 5 cm. To bound memory, the reference may be thinned to at most 5 mm voxels; state the voxel size.
- **Point-to-point distances:** at least three disjoint endpoint pairs, at least one longer than 5 m. Each endpoint is a sharp, static feature (a table or box corner, a door-frame corner) located independently in the laser cloud (frozen laser-frame coordinates) and in the fused cloud (picked from an RGB pixel plus its depth in a named frame). Report `d_recon − d_laser` in cm, the picking uncertainty, occlusion and the viewing range. The section spans only about 5.6 × 5.3 × 4.1 m, so a pair longer than 5 m is feasible only across the section diagonal. If no such pair is visible in both the laser cloud and the fused frames, report the gate as **blocked**. Do not substitute a shorter pair or invent an endpoint.

## Thresholds (pinned before any evaluation run)

These were committed before the static sequence was downloaded and before the pilot output was read. They follow the expected noise of a structured-light sensor at 1–4 m (roughly 1–4 cm) plus mocap and calibration error.

| Gate | Pass |
|---|---|
| Cloud-to-reference median, variant (a), evaluation regions | ≤ 3.0 cm |
| Cloud-to-reference p90, variant (a) | ≤ 8.0 cm |
| Each endpoint pair, variant (a), \|d_recon − d_laser\| | ≤ 5.0 cm, and ≤ 1.5% of length for the > 5 m pair |
| Coverage inside section bounds | ≥ 30% of fused points, otherwise the run is inconclusive |

If a gate cannot be computed, the result is **incomplete**, not passed. Changing a threshold after seeing results requires a new committed version of this file and both results reported.

## Report

Each report records: the sequence and its digests; the frame count and stride; the maximum pose Δt; the variant (a) and (b) metrics; the registration delta, if any; the split file's digest; the endpoint table; any incomplete gates; and the exact command and output. Label the method `laser_scan`.

## Pilot (pose-chain smoke test, not a protocol result)

On 2026-12-12 we converted the dynamic `rgbd_bonn_synchronous` sequence with `convert-bonn` (publisher policy), mapped it with `ordo map` (stride 2, 165 fused frames) and compared it with the laser section, with no registration. The median cloud-to-reference distance was 5.24 cm. The p90 hit the 15 cm search cap, and 28.5% of points lay beyond 15 cm. People moving in the scene dominate the tail. The chain places the cloud in the laser frame, but this sequence says nothing about accuracy.

## Results

The static and placed-box runs, with the gates applied, are in [bonn-run.md](bonn-run.md). The static run fails the median and p90 gates, and the point-to-point gate is blocked.
