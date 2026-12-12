# Bonn RGB-D odometry drift against motion capture

On `static_close_far`, RGB-D-only odometry tracked the first 4.56 s, with **2.60 cm ATE RMSE** and **18.41 cm endpoint drift (10.99%)** over that prefix. It did not reach the mocap-observed return. On `placing_nonobstructing_box`, tracking reached the last frame; at the last interior return within 30 cm of the start, the estimated gap was **1.545 m**, versus **0.299 m** in mocap. This is an open-loop odometry benchmark, not an evaluation of the mocap-posed Bonn maps or the Ordo walks.

## Measured results

| Metric | `static_close_far` (partial) | `placing_nonobstructing_box` |
|---|---:|---:|
| RGB rows / tracked / scored | 1,752 / 138 / 137 | 721 / 720 / 719 |
| Scored RGB endpoints; elapsed between them | 1–137; 4.557 s | 1–720; 24.097 s |
| Alignment samples (first 2 s) | 59 | 59 |
| Largest RGB-to-mocap timestamp difference | 16.61 ms | 16.74 ms |
| Mocap path length over scored samples | 1.675 m | 2.663 m |
| ATE RMSE | 2.60 cm | 99.12 cm |
| Endpoint drift | 18.41 cm (10.99%) | 121.54 cm (45.64%) |
| Translational RPE per metre | 0.265 m/m | 1.979 m/m |
| Angular RPE per metre | 34.25 °/m | 82.33 °/m |
| First-to-last **scored** gap, estimate vs mocap | 1.642 vs 1.622 m | 1.461 vs 0.472 m |
| Last interior return after leaving the 30 cm start radius | RGB 1667 (56.002 s): **no estimate**, 0.292 m mocap | RGB 414 (13.840 s): **1.545 vs 0.299 m**, 1.245 m excess |
| Wall-clock runtime (exit 0, CPU) | 24.335 s | 106.216 s |

The final RGB frames are not loop closures: the full-sequence mocap displacements from the first scored position are 0.880 m and 0.472 m, respectively. The static gap at frame 1667 is reference-only; there is no full-sequence static drift or static loop-gap estimate. Endpoint drift is a vector position error, not the difference between the two start-to-end gap lengths. For example, the static prefix travels nearly the right net distance but does not reach the right position.

## Method and judgment calls

- **Tracking:** Use each available RGB/depth pair as a keyframe. In depth-time order, pair to the nearest unused RGB within 20 ms. Apply Bonn's published RGB intrinsics and distortion to back-project registered depth at ORB keypoints and to project into the next RGB image. Sample nearest pixels; accept 0.2–8.0 m. Use TUM's 5000 counts/m and the fixed Bonn publisher depth factor (~1.0593), not a scale fitted to this run. Use up to 2,000 ORB features and mutual Hamming matches passing a 0.75 ratio in both directions.
- **Motion:** Rigid PnP-RANSAC (150 iterations, 99% confidence, 2.5 px; at least 12 and 30% inliers). Refit the consensus with iterative PnP initialized to identity, the short-baseline prior, and recheck reprojection and positive depth. Invert each source-to-target step when composing camera-to-world poses. A rejected frame gets no pose. Try the last tracked frame across gaps up to 120 ms; after that the remaining trajectory is disconnected and not scored. No interpolation, relocalization, motion sensor, or mocap is used for tracking.
- **Evaluation:** Open `groundtruth.txt` only after tracking. Match each tracked RGB timestamp to the closest mocap sample within 20 ms (earlier on ties); use the publisher's rigid marker-to-optical-camera transform. Align once with an unscaled SE(3) least-squares position fit on matches at or before `first listed RGB time + 2 s`. ATE is the RMS of aligned camera-centre errors; endpoint drift is the last such error divided by the sampled mocap path for the percentage. For each consecutive associated pair, compute `inv(relative_reference) @ relative_estimate`. Sum the translation norms (or rotation angles) and divide by the sum of mocap chord lengths for those same pairs, including any short bridged gaps. This is normalized consecutive-pair RPE, not error over a fixed one-metre baseline. A return is the last sample back within 0.3 m of the first scored position after leaving that radius, not a pose chosen for low odometry error.
- **Change after the pilot:** The initial EPNP-only run produced a 1.31 m / 72° step at static RGB 137 and lost tracking immediately afterwards. A generated noisy near-planar example reproduced a spurious EPNP translation. Added the iterative refit and consensus check, then reran both sequences with the same matching thresholds. The table reports only the revised method. The refit reduced the static endpoint error but did not recover the disconnected tail.

## Failed frame ranges

Indices are zero-based, inclusive, and refer to sorted RGB list rows (excluding comments) unless marked as depth. On both sequences RGB 0 was tracked but had no mocap sample within 20 ms.

| Sequence | Untracked RGB | Listed depth files absent |
|---|---|---|
| `static_close_far` | 138–140 PnP rejected; 141–1233, 1235–1392, 1394–1751 disconnected; 1234 and 1393 had no depth pair | 33, 263, 490, 552–553, 720, 944, 1089, 1176, 1395, 1399, 1404, 1625, 1628, 1702 |
| `placing_nonobstructing_box` | 554 had no depth pair; the next pose was estimated directly from the preceding tracked frame | 142, 374, 601 |

A diagnostic against the last static keyframe found just 11, 6 and 4 mutually matched points with valid source depth at RGB 138–140, below the 12-inlier minimum even before rejecting outliers. An IMU could help constrain motion through brief visual dropouts. Relocalization and verified loop closure could reconnect the static tail and constrain the box sequence's 1.245 m excess gap; global bundle adjustment could spread the correction across views rather than leave all the error at the revisit. These are remedies to test, not measured improvements. The box sequence's moving foreground may contribute to the local error; no foreground ablation or independent calibration check was run.

## Reproduce and verify

Run from the repository root. The two timings above are from concurrent commands, sharing the machine with the acceptance checks; OpenCV used one thread per run. `drift.json` and `trajectory.npz` are local only, under the `--output` directories.

```sh
root=/home/deepjyoti/Documents/Assigment/Ordo-assignment
out="$root/.orchestration/score-gaps/bonn-drift"
time uv run --locked python -m scripts.benchmark.bonn_drift "$root/data/external/bonn-rgbd/extract-static_close_far/rgbd_bonn_static_close_far" --output "$out/static_close_far"
time uv run --locked python -m scripts.benchmark.bonn_drift "$root/data/external/bonn-rgbd/rgbd_bonn_placing_nonobstructing_box" --output "$out/placing_nonobstructing_box"
```

Checked both exported trajectories against the original timestamp lists: nearest mocap samples, alignment sample counts, ATE, endpoint drift, translational RPE, and untracked RGB ranges agreed with the summaries. A separate reference-only lookup found the static return at RGB 1667. Generated tests cover prefix-only alignment, known drift and gap, rotation-aware relative pose error, rigid motion recovery with outliers, and a noisy near-planar step. Ruff lint/format, strict Pyright and the full unittest suite passed (186 tests). No full static trajectory, independent repeatability run, or loop-closure improvement was verified.
