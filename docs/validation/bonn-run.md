# Bonn RGB-D stand-in walks: conversion, map and laser comparison

The Bonn RGB-D Dynamic Dataset stands in for the assignment's two walks. Here, "before" is `rgbd_bonn_static_close_far` and "after" is `rgbd_bonn_placing_nonobstructing_box`, in which a person places a box. The reference is the publisher's Leica BLK360 section, so the method is `laser_scan`, **not a tape measurement**. This page covers neither the user's scene nor phone poses. See [bonn-benchmark-protocol.md](bonn-benchmark-protocol.md) for the pinned protocol.

## Commands

```sh
uv run --locked --python 3.13 python -m ordo convert-bonn --sequence data/external/bonn-rgbd/rgbd_bonn_static_close_far --output .orchestration/bonn-run/before/converted
uv run --locked --python 3.13 python -m ordo map --capture .orchestration/bonn-run/before/converted --output .orchestration/bonn-run/before/map --frame-stride 10 --max-depth-m 4.0
uv run --no-project --python 3.13 --with numpy --with scipy python -I scripts/benchmark/bonn_laser_compare.py --map-cloud .orchestration/bonn-run/before/map/cloud.ply --laser-xyz data/external/bonn-rgbd/derived/laser_xyz_f32.npy --boxes scripts/benchmark/bonn_corner_boxes.json --output .orchestration/bonn-run/before/laser-compare.json
```

The "after" commands are the same with `after` and `rgbd_bonn_placing_nonobstructing_box`. `laser_xyz_f32.npy` holds the section PLY's `x y z` columns as float32. Every output is git-ignored.

## What `convert-bonn` does (`ordo/bonn.py`)

- **Association.** Each depth frame, in time order, takes the nearest unused RGB frame within 20 ms. A list row whose file is missing from the archive is reported (`listed_but_absent`) and never paired.
- **Poses.** Ground-truth marker poses are interpolated to the depth timestamp: linear for translation, slerp for rotation. Interpolation runs only between bracketing samples at most 0.1 s apart. A frame outside that range gets no odometry row, so `ordo map` ledgers it as a missing pose; nothing is extrapolated.
- **Marker to camera.** The publisher's chain `T_ROS⁻¹ · T_marker · T_ROS · T_m` is applied. Published `T_m` equals 1.0593 × a rotation, with anisotropy 1.0e-4. Odometry stores the rigid part. Under the default `--scale-policy publisher`, the 1.0593 factor is folded into depth, which is exact for a pinhole back-projection. `--scale-policy rigid` drops the factor.
- **Depth.** Depth uses the TUM convention the Bonn page points to: 5000 counts per metre. Output is written as 16-bit millimetres.
- **Calibration and provenance.** Bonn K goes to `camera_matrix.csv`, and the 640×480 domain to `calibration_size.json`. Distortion is not applied. `provenance.json` records the list-file SHA-256s, the constants, the association gaps and the missing frames.

## Results (2026-12-12; i5-12450H, CPU only; other agents were sharing the machine)

| | before (static_close_far) | after (placing_nonobstructing_box) |
|---|---|---|
| Archive SHA-256 (verified) | `a9fa11127385728c167df64eae8dd36609f61c1cff4a3d9f2b9af79579677ce2` | `8eda7eabf1f71217d202d12f438201146a1488c1eb3664e21f490701934b9bcc` |
| Frames written / posed | 1750 / 1748 (`000000`, `000001` precede GT) | 720 / 718 (same) |
| RGB↔depth gap max / median | 16.67 / 8.45 ms | 16.68 / 7.86 ms |
| Listed but absent files | 15 depth | 3 |
| Ledger pose coverage | 0.9989, longest missing run 2 frames | 0.9972, 2 frames |
| Fused frames (stride 10) | 175 | 72 |
| Cloud (1 cm voxels, support ≥2) | 1,990,985 | 1,302,278 |
| RGB pairing check | `assumed` (offset 0 wins 105/288), so uncoloured | `assumed` (71/119), so uncoloured |
| Floor | supported, 1.15° from +Y, cameras 0.93–2.03 m above (median 1.57) | supported, 0.79°, cameras 1.29–1.59 m (median 1.41) |
| Path / start–end gap | 22.46 m / 0.88 m (not loop drift) | 2.66 m / 0.47 m |
| `ordo map` runtime | 472 s | 124 s |
| `convert-bonn` runtime | 588 s | 297 s |

The default `--frame-stride 2` run on "before" was killed by the OOM killer after 904 s (exit 137) on this shared 15 GiB machine. Stride 10 and a 4.0 m depth cap match the pinned protocol.

### Laser comparison (no registration; publisher pose chain)

| Gate (pinned in `0dcf0cc`) | before | after |
|---|---|---|
| Map points inside section bounds (≥30%) | 70.8% pass | 99.9% pass |
| Cloud-to-reference median (≤3.0 cm) | **3.08 cm, fail** | 1.68 cm, pass |
| Cloud-to-reference p90 (≤8.0 cm) | **11.54 cm, fail** | 5.66 cm, pass |
| Points under 5 cm | 66.1% | 87.2% |
| Points at the 15 cm search cap | 5.9% | 1.4% |

The "after" sequence contains a person and a box that the laser scan lacks, so part of its tail is real scene difference, not reconstruction error. These distances cover all map points inside the section bounds. The protocol's separate evaluation-region split file was never frozen (see "Gates not met").

### Point-to-point (room corners as three-plane intersections, boxes frozen in `4e947c4`)

The laser section resolves all four corners; their plane RMS is ≤5.5 mm. The maps resolve only these:

| Corner | Laser (m) | Map (m) | Offset map − laser (cm) |
|---|---|---|---|
| A floor/left/back (before map) | (−2.786, −0.004, −4.998) | (−2.718, −0.028, −4.988) | (+6.7, −2.4, +0.9), \|7.2\| |
| B floor/right/back (after map) | (2.505, −0.007, −5.004) | (2.429, 0.004, −5.006) | (−7.6, +1.1, −0.3), \|7.7\| |

No single map contains two corners, so the point-to-point gate is **blocked**: the right wall and ceiling are outside the before map (x ≤ 1.33 m, y ≤ 2.59 m), and the left wall and ceiling are outside the after map. One cross-sequence distance is possible because both maps are in the same mocap/laser frame:

| Pair | Laser | Map | Signed | Abs |
|---|---|---|---|---|
| A (before) – B (after) | 5.291 m | 5.147 m | −14.4 cm | 14.4 cm (2.7%; the >5 m gate allows 1.5%) |

**Correction (later run, [bonn-distances.md](bonn-distances.md)).** Refitting the same corner boxes with RANSAC plus a least-squares refit gives 5.209 m (−8.1 cm), and the new laser-frozen boxes give 5.215 m (−7.6 cm). The old trimmed fit reproduces 5.147 m exactly; the difference is corner A, on a thick, partly doubled wall in the before map. Treat corner placement as uncertain by about 6 cm. Wall-to-wall over the same span is −2.1 cm.

Both side walls sit about 7 cm inside the laser walls, which is consistent with the map being about 3% too small at about 2.5 m range. Unapplied lens distortion, depth-sensor bias, or the unexplained `T_m` scale could each contribute. None of these was isolated. `scripts/measure_scale.py --metric` was not used, because it needs three held-out checks within one map and only this one cross-map distance exists.

## Gates not met and not verified

- The static "before" run fails the pinned median and p90 cloud gates. The point-to-point gate (three disjoint pairs, one >5 m, in one map) is blocked. Defining new endpoints after seeing the maps would require a new, separately committed box version; that was not done.
- **Deviations from the protocol.** Fusion is `ordo map`'s 1 cm voxel average with view support ≥2, not raw concatenation. Poses are interpolated, not nearest-sample. No evaluation-region split was frozen. Variant (b) (rigid `T_m`, `--scale-policy rigid`) was not run.
- Depth scale 5000 comes from the TUM page the Bonn page links to. It was not independently measured.
- RGB↔depth pairing stayed `assumed`, because the edge-correlation check is weak on Bonn's slow, textured motion. The clouds are therefore uncoloured.
- This is not a tape check, and it measures neither the user's walks nor phone poses.
