# LaMAR HoloLens 2 sessions (`hl_*`) and `ordo convert-lamar`

LaMAR (ETH Zurich / Microsoft) records head-worn HoloLens 2 walks through the same buildings months apart. It is the closest public match to Ordo's wearable. The dataset is **CC BY-SA 4.0**: derived frames must keep that licence and the attribution. This repo stays code-only, so converted output goes under the git-ignored `.orchestration/`.

## Sources

- `microsoft/lamar-benchmark` `CAPTURE.md`, "Session data": `sensors.txt`, `rigs.txt` and `trajectories.txt` follow Kapture, "but the pose convention is reversed": `rigs.txt` holds camera-to-rig and `trajectories.txt` holds sensor-to-world transforms. Depth maps are "16-bit PNG images scaled by `scantools.utils.io.DEPTH_SCALE`".
- `scantools/utils/io.py:9`: `DEPTH_SCALE = 1000.` (millimetres). Lines 20–31: comma-separated rows, whitespace stripped, `#` comment lines.
- `scantools/capture/pose.py:49–50`: `Pose.from_list` reads `qw, qx, qy, qz, tx, ty, tz, *covar`, with an optional 36-value covariance (lines 51–59). Lines 128–129: composition is `R = R1 R2`, `t = t1 + R1 t2`, so applying a pose to a point gives `p' = R p + t`.
- `scantools/capture/trajectories.py:87`: the columns are `timestamp, device_id, qw, qx, qy, qz, tx, ty, tz, *covar`. `rigs.py:61`: the columns are `rig_id, sensor_id, qw, qx, qy, qz, tx, ty, tz`.
- `scantools/capture/records.py:104,133,137`: `images.txt` holds `timestamp, sensor_id, image_path` and `depths.txt` holds `timestamp, sensor_id, depth_path`. Paths are relative to `raw_data/`.
- `scantools/capture/sensors.py`: `sensor_id, name, sensor_type, model, width, height, params…`. Width and height come before the model parameters, and the model is COLMAP's (`PINHOLE` = `fx, fy, cx, cy`).
- `RAW-DATA.md`, "HoloLens sessions": `gravity.txt`, `components.txt` and `imu.txt` are listed as extra files. Odometry and gravity "are only consistent within a sub-map". `depth_LUT.npy` is an H×W×2 table that maps (row, col) to (x, y) on the normalised image plane. Depth values are "the length / norm of each ray, and not the z coordinate".

## What a session contains (inspected: `hl_2021-06-02-13-24-10-499`)

| File | Content in this session |
| --- | --- |
| `sensors.txt` | Four **greyscale** VLC tracking cameras: `hetlf` GrayLeftFront, `hetrf` GrayRightFront, `hetll` GrayLeftSide, `hetrr` GrayRightSide. Each is `PINHOLE` 480×640 (portrait), with fx≈364 and fy≈362. The file also lists wifi, bluetooth, accelerometer, gyroscope and magnetometer. **There is no RGB/PV camera.** **No distortion coefficients**: the model is plain pinhole. |
| `rigs.txt` | `# camera-to-rig`. One rig, `hetrig`, holds the 4 cameras, `depth`, `gyro_sensor` and `accel_sensor`. `hetlf` is the rig origin (translation 0, rotation 90° about z). |
| `trajectories.txt` | `# camera-to-world`. 14,263 rows for `hetrig` over 169.4 s. These are the device's own poses: the first row is ≈identity, so the frame is **session-local**. |
| `images.txt` | 14,865 rows, about 3,700 per camera at ≈30 Hz (median step 33,015 µs). Images are JPEG under `raw_data/images/<cam>/<timestamp>.jpg`. |
| `depths.txt` | 851 rows from sensor `depth` at 5 Hz (step 200,000 µs). The raster is a 320×288 16-bit PNG of ray length in mm, 0 = no return. This matches the HoloLens 2 long-throw ToF. `depth` has an extrinsic in `rigs.txt` but **no entry in `sensors.txt`**: its intrinsics are `depth_LUT.npy` (288×320×2, float64). |
| `gravity.txt` | `# down-in-keyframe`, a unit down vector per rig timestamp. Checked: `R_world_from_rig(t) · down(t)` is constant over the walk (p95 spread 0.40°, max 1.15° over 14,247 samples). The vector is therefore down in the rig frame at t. |
| `imu.txt` | `timestamp, sensor_id, x, y, z` for `accel_sensor` (m/s², ≈1.1 kHz), `gyro_sensor` and `mag_sensor`, all in sensor axes. |
| `components.txt` | `# timestamp_us, rig, cc_idx`: the sub-map component of each pose. In this session all 14,263 poses are in component 0. The converter keeps the largest component and marks poses from any other component as missing. |
| `info.txt` | `depth min 500mm`, `depth max 5460mm`, `depth confidence filter >100`. Depth is pre-filtered and has no confidence raster, so none is written. |
| `bt.txt`, `wifi.txt` | Radio scans. Not used. |

**Timestamps** are integers on one device clock in **microseconds**. Evidence: the `components.txt` header says `timestamp_us`, the image step is 33,015 at 30 Hz, the depth step is 200,000 at 5 Hz, and the walk spans 169 s. 3,716 of 3,725 `hetlf` image timestamps and 847 of 851 depth timestamps have an exact `trajectories.txt` row.

**Common frame:** no. Each raw `hl_` session's trajectory starts at ≈identity in its own odometry frame. LaMAR's cross-session alignment (`proc/alignment*`, `registration/`) is not in these session zips. The two converted walks therefore **cannot be compared directly** without a registration step.

## Conversion (`ordo convert-lamar`)

```bash
uv run --locked --python 3.13 python -m ordo convert-lamar \
  --session data/external/lamar/hl_2021-06-02-13-24-10-499 \
  --output .orchestration/lamar-run/s2021 [--camera hetlf] [--stride 1]
```

- **Camera:** the session has no RGB, so the default is `hetlf`, falling back to `hetrf`, `hetll`, `hetrr`. `hetlf` is front-facing and is the rig origin. The grey JPEGs are encoded into `rgb.mp4` (H.264, no B-frames). Output frame `k` is the `k`-th kept image in timestamp order and is also video sample `k`, as `ordo map`'s pairing rule expects.
- **Pose:** `camera_to_world = G · world_from_rig(t_image) · rig_from_camera`. Every transform maps source-frame points into the target frame (`p' = R p + t`). The LaMAR camera frame is the COLMAP/OpenCV optical frame (+X right, +Y down, +Z forward), the same as the Stray export, so no axis flip is applied. `G` is a fixed rotation that sends the mean world-down from `gravity.txt` to −Y, giving ARKit-like +Y up. `ordo map`'s floor check relies on that. G is recorded in `provenance.json`.
- **Missing poses:** a pose is used only when `trajectories.txt` has a row at exactly the image timestamp. Nothing is interpolated. A frame without one stays in the video and in `frames.csv` (`pose = missing…`), but has no `odometry.csv` row and no depth.
- **Depth:** only depth frames whose own timestamp is exactly posed are used. Each one is assigned to its nearest posed output frame within `--max-depth-dt-ms` (default 50 ms). A depth frame feeds at most one output frame, so fusion's view support is not inflated by reuse. Both poses are exact, so device motion between the two timestamps is compensated; only scene motion within Δt is not. Each valid pixel becomes `range · normalize([x, y, 1])` from the LUT. It is moved to world with `world_from_rig(t_depth) · rig_from_depth`, then into the camera at `t_image`, and splatted with a nearest-surface z-buffer into a 240×320 raster. That raster is half the camera's resolution with the same field of view, so `ordo map` rescales K. Values are uint16 **millimetres of camera z**. Holes stay 0, and no filling is done. At 5 Hz depth against 30 Hz images, roughly one frame in six gets depth.
- **Distortion:** none is published (`PINHOLE`), so none is applied. Whether the JPEGs were rectified on export has not been checked.
- **IMU:** each accelerometer row is paired with the nearest gyroscope row within 2 ms. Both stay in their own sensor axes. The magnetometer is dropped.
- **Provenance:** `provenance.json` records the source, licence, session ID, camera, options, the list of conversions, G and its spread, and counts.
- **Gravity:** G is applied only when the p95 spread of world-down across the kept component's poses is ≤ 2°. Otherwise the world axes are left as recorded, and `provenance.json` says so.

## Second session (`hl_2022-01-14-15-38-53-411`): fragmented odometry

This session has the same sensors (4 grey cameras, long-throw depth). Its cameras run at about 15 Hz, and its depth has gaps of up to 2 s. Its trajectory is split into **74 sub-map components** (`components.txt`). Only 1,614 of 3,662 `hetlf` images have a pose in any component, with a 27.9 s gap in the middle. The largest component holds 116 `hetlf` frames and covers 7.0 s. Odometry is only consistent within one component, so the converter keeps the largest one. **The 2022 walk therefore converts to a 4.7 m fragment, not a full walk.** Stitching components needs LaMAR's processed alignment, which these zips do not contain.

## Real runs (2026-12-12, i5-12450H, CPU only, machine shared with other jobs)

```bash
uv run --locked --python 3.13 python -m ordo convert-lamar --session data/external/lamar/<session> --output .orchestration/lamar-run/<s>
uv run --locked --python 3.13 python -m ordo map --capture .orchestration/lamar-run/<s> --output .orchestration/lamar-run/<s>-map
```

| | s2021 (`hl_2021-06-02-13-24-10-499`) | s2022 (`hl_2022-01-14-15-38-53-411`) |
| --- | --- | --- |
| Convert runtime | 394 s (wall 397 s, 0.95 GB RSS) | 97 s (wall 98 s, 1.38 GB RSS) |
| `hetlf` frames / posed / missing | 3,725 / 3,716 / 9 | 3,662 / 116 / 3,546 (other components or no row) |
| Frames with depth | 844 (of 847 posed depth frames) | 32 (of 35 posed in kept component) |
| Gravity alignment | applied, p95 spread 0.40° | not applied: p95 spread 12.1° within component 5 |
| `ordo map` runtime | 182.7 s | 32.7 s |
| RGB↔depth pairing check | `verified_by_image_check`: offset 0 wins 104/136 | `assumed` (only 3 frames checkable); cloud left uncoloured |
| Floor | supported, 0.34° from +Y; camera median 1.90 m above it | unsupported (world not gravity-aligned; plan labelled NOT floor-aligned) |
| Cloud (≥2 views, 1 cm) | 2,276,238 voxels | 75,325 voxels (16 fused frames) |
| Path length | 121.6 m | 4.75 m (7 s fragment) |
| Start–end gap | 0.064 m | 1.10 m (fragment; not a loop) |

s2021's top-down view shows a coherent corridor with side rooms, and the walk ends next to its start. The 6 cm gap is between the first and last positions. Return to the same spot is not independently verified, so this is not a drift measurement. The pairing check passing on reprojected depth is evidence that the composition order and the depth LUT/extrinsic handling are right. A wrong extrinsic would decorrelate depth edges from image edges.

## Not verified

- Whether the grey JPEGs are already undistorted (the model is plain PINHOLE).
- The sign of `rigs.txt` for the `depth` sensor beyond the pairing check above. There is no independent target.
- Pose accuracy. The trajectories are device odometry used as recorded.
- Cross-session alignment. The sessions are not in a common frame.
- IMU units and axes beyond the accelerometer magnitude (≈9.8 m/s² at rest).
- `ordo map`'s ledger lists only frames with a pose or depth, so its `pose_coverage` of 1.0 excludes frames whose pose is missing. Use `frames.csv` or `provenance.json` counts for true coverage.
