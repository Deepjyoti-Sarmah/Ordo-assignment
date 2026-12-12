# Dense map, pose ledger, and RGB pairing (`ordo map`)

```bash
uv run --locked --python 3.13 python -m ordo map \
  --capture /abs/path/to/stray-export --output .orchestration/map-run/<name>
# options: --frame-stride 2 --voxel-size-m 0.01 --min-confidence 2 \
#          --min-view-support 2 --max-depth-m 5.0
```

The command works on any Stray Scanner export directory: either the legacy layout (shared `camera_matrix.csv`) or the current one, where `odometry.csv` also has `fx, fy, cx, cy` per frame. The current layout's distortion columns are ignored, and the report says so. It needs `ffmpeg`/`ffprobe` on `PATH` when `rgb.mp4` is present. Exit status is 1 only for input or execution errors. A failed or unsupported check (pairing, floor) is still written to the report with exit 0.

## Outputs (local only; `.orchestration/` and `*.ply` are git-ignored)

| File | Content |
| --- | --- |
| `cloud.ply` | Binary LE: float `x y z` (1 cm voxel centroids, native ARKit world, metres), uchar `red green blue` (only when pairing is verified), ushort `view_support` (distinct source frames observing the voxel). Points are kept only where high-confidence depth landed; there is no interpolation. |
| `ledger.json` | One record per source frame ID (union of odometry and depth). Each record has the odometry timestamp, a 4×4 camera-to-world pose, image-domain and depth-raster K, the depth/confidence files, the paired video sample and its PTS, and the fusion status. A missing pose, depth, or RGB is `null` with a reason. Poses are never interpolated. The summary gives coverage and the longest missing pose run. |
| `trajectory.csv` | `frame_id, timestamp_s, x_m, y_m, z_m, height_above_plan_floor_m` for every posed frame. |
| `topdown.png` | Plan view looking down the fitted floor normal. Each cell shows the highest point between 0.10 m below and 1.80 m above the floor, which removes the ceiling. Unobserved cells stay dark grey. The image also shows the camera path (yellow, green start, red end) and a scale bar. |
| `scene.json` | Viewer manifest derived from the report: `version 1`, `up_axis`, `path_m`. |
| `report.json` | Options, frame counts, pairing rule/status/evidence, calibration source, accepted/rejected depth samples, cloud stats, floor candidates and the chosen floor, plan basis, path length, start–end gap, runtime, hardware, and the list of what is not verified. |

## RGB↔depth pairing

**Rule:** encoded video sample *k*, in presentation order with the MP4 edit list ignored, pairs with source frame ID *k*.

Evidence for the pinned sample `8653a2142b`:

- **Source code** (Stray Scanner `e90e1a8`, `DatasetEncoder.swift`). Each kept ARFrame appends one video sample and writes depth, confidence, and odometry in the same call. The video PTS is a frame counter on a 1/60 s timescale.
- **Container.** With the edit list ignored there are 412 samples, at PTS 0, 4, …, 1644 ticks (1/60 s), evenly spaced at 1/15 s. Odometry has 412 rows, also at 1/15 s (step 0.066671–0.066672 s). The edit list starts presentation one sample late, so a default decode shows 411 frames. The hidden sample is raw sample 0: decoded pixels of default frame *j* equal raw sample *j*+1 (checked on every 50th frame). Under the default decode, frame `000000` has no RGB. With the edit list ignored, every frame has RGB.
- **Image check, run on every capture.** Every 6th frame's log-depth edge map is correlated with RGB edge maps at temporal offsets −3…+3. On the sample (68 frames), offset 0 has mean r = 0.335 versus ≤ 0.134 for every other offset, and offset 0 wins 61 of 68 frames. The status is `verified_by_image_check`. Colour is applied only in that state. If the check gives `assumed` or `contradicted`, the cloud is written uncoloured.

The check establishes the temporal ordinal. It does not establish sub-pixel spatial registration. That relies on ARKit's `sceneDepth` being registered to `capturedImage` with the same field of view. RGB is area-resampled to the 256×192 depth raster, so colour is a 7.5×7.5 px average.

## Floor

Sequential RANSAC (2 cm threshold, up to 12 planes) runs on the fused voxels and is refined by least squares. A floor candidate must meet all of these:

- at least 3% of points are inliers;
- at most 2% of points lie more than 5 cm beyond the plane;
- every camera is 0.3–2.5 m above it;
- the plane tilts no more than 30° from ARKit's declared +Y.

Geometry alone cannot tell a floor from a ceiling, so the declared axis is used only to make that call and is reported. Every candidate is listed with its rejection reasons. If no candidate qualifies, the plan is labelled **NOT floor-aligned** and uses the declared axis.

## Real run (sample `8653a2142b`, defaults, 2026-12-12)

i5-12450H, 12 logical cores, 15.3 GiB, CPU only. Runtime 19.1 s.

- **Frames:** 412 frames, all posed (coverage 1.0, no missing run). All 412 have depth, and all 412 have RGB under the rule. With stride 2, 206 frames were fused.
- **Depth samples** (fused frames): 8,319,857 accepted, 1,751,515 rejected for confidence below 2, 53,940 rejected beyond 5 m, and 0 with zero depth.
- **Cloud:** 1,493,366 coloured voxels after requiring view support ≥2 (2,749,875 before). View support has median 3, p90 8, max 29.
- **Floor:** supported. The normal is 0.41° from declared +Y; 5.1% of points are inliers and 0.04% lie beyond it. Camera heights above the floor are 1.10–1.66 m (median 1.44 m).
- **Path:** 9.26 m long. The start–end gap is 3.48 m. The walk is not known to return to its start, so this gap is **not** loop-closure drift.

## Not verified

- Absolute scale. There are no tape measurements.
- Pose accuracy and drift. Poses are used as recorded.
- Spatial RGB registration beyond ARKit's alignment.
- That the floor is a floor rather than a ceiling. This relies on the declared ARKit +Y.
- The pose convention of the current (per-frame K) export format. It is assumed to match legacy and has not been checked against a current-format capture.
