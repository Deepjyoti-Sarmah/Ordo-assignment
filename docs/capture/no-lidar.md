# Captures without LiDAR

## What the apps export

**Stray Scanner is iOS-only.** The [scanner repo](https://github.com/strayrobots/scanner) describes it as an iOS RGB-D app for LiDAR devices, and the App Store listing says it requires LiDAR. There is no Stray Scanner Android app: `strayrobots/StrayScannerAndroid` returns 404, and a web search found no port. Its [`DatasetEncoder.swift`](https://github.com/strayrobots/scanner/blob/main/StrayScanner/Helpers/DatasetEncoder.swift) writes depth and confidence only when `frame.sceneDepth` exists. Otherwise it logs `scene depth missing` and still writes `rgb.mp4`, `odometry.csv` and `imu.csv`. On a non-LiDAR iPhone, then, we expect an export with no `depth/` or `confidence/`. That conclusion comes from reading the code. We have not run the app on such a device.

The current [format doc](https://github.com/strayrobots/scanner/blob/main/docs/format.md) and `OdometryEncoder.swift` add per-frame intrinsics to `odometry.csv`. The header is `timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y`. `camera_matrix.csv` is still written "for backwards compatibility". `ordo.capture` now accepts both the 9-column and the 15-column header. It ignores the per-frame intrinsics and uses the shared matrix, as before. The pose is unchanged: `simd_quatf(camera.transform) * q_AC`, where `q_AC` is a half-turn about X, so it is optical camera-to-world.

**MultiScan (Android, ARCore)** is described in the [docs](https://3dlg-hcvc.github.io/multiscan/read-the-docs/scanner/index.html). The facts below come from its source at [`smartscenes/multiscan`](https://github.com/smartscenes/multiscan) `main` (`scanner/android/.../ARCoreVideoCaptureActivity.java`, `model/CameraFrameInfo.java`, `model/CameraInfo.java`, `fio/CustomStreamWriter.java`, `reconstruction/scripts/bridge.py`):

| File | Content |
|---|---|
| `<ts>_<androidId>.mp4` | ARCore session recording (`RecordingConfig.setMp4DatasetFilePath`). The first video track is the camera. |
| `<stem>.jsonl` | One JSON object per rendered frame while recording. `timestamp` is `Frame.getTimestamp()` in ns. `transform` is `Camera.getPose().toMatrix()`: a 16-value column-major local-to-world matrix in OpenGL camera axes (+X right, +Y up, −Z forward, relative to image readout, not the display). `intrinsics` is a 9-value column-major K for the unrotated CPU image (`getImageIntrinsics`). The file also has quaternions (`xyzw`), the Android sensor pose and `exposure_duration`. |
| `<stem>.depth.zlib` | Raw deflate (`Deflater(nowrap=true)`) of concatenated little-endian uint16 raw-depth rasters in mm (`acquireRawDepthImage`, masked `& 0x1FFF`). Written only when the device supports the ARCore Depth API. |
| `<stem>.confidence.zlib` | Raw deflate of uint8 0–255 confidence rasters (`acquireRawDepthConfidenceImage`). |
| `<stem>.json` | Metadata. `streams[i].resolution` is `[height, width]`; stream 0 is the CPU image and stream 1 is depth. It also has `depth_unit: "mm"` and `depth_confidence_value_range: [0, 255]`. Every `frequency` is hard-coded to 60. |

There is no IMU file. The ARCore activity never starts `IMUSession`; that class belongs to the plain-camera activity. Upstream pairs jsonl line *i*, video frame *i* and depth frame *i* by index.

## Commands

```bash
# MultiScan export -> Stray layout (rgb.mp4 is a symlink; nothing is copied or modified)
uv run --locked --python 3.13 python -m ordo convert-multiscan --input SCAN_DIR --output OUT_DIR

# Fill missing depth (needs the optional extra: uv sync --locked --python 3.13 --extra depth)
uv run --locked --python 3.13 --extra depth python -m ordo depth --capture OUT_DIR --output OUT_DIR-depth [--stride N]
```

What `convert-multiscan` does:
- Optical camera-to-world is `transform` (column-major) with camera Y and Z negated, the same flip as upstream `bridge.py`.
- The median per-frame K is rescaled from the CPU-image domain to the video's pixel size. A different aspect ratio is an error. Use `--intrinsics-size WxH` when the metadata is missing.
- The output gets `calibration_size.json` (video width and height), which `ordo.capture` uses in place of Stray's fixed 1920×1440 domain.
- ARCore confidence maps to Stray's 0/1/2 as `<64 / <192 / ≥192`. This is our choice, not an upstream rule.
- `conversion_report.json` records the frame counts of each stream and what was dropped.

What `ordo depth` does:
- Runs `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, pinned to revision `8078d68a` and checked against the `model.safetensors` SHA-256, on CPU. Weights go to the Hugging Face user cache, outside the repo.
- Writes 256-wide uint16-mm `depth/`, heuristic `confidence/` (0 invalid, 1 depth discontinuity, 2 smooth), the selected `odometry.csv` rows, the calibration files and links to `rgb.mp4`/`imu.csv`.
- Writes `depth_provenance.json`, which labels the depth `estimated_monocular` and records the model, hash, stride, runtime, CPU, cores, RAM and load average.
- **Scale:** each selected frame is matched (ORB) to the next frame at least 10 cm away. Matches are triangulated with the recorded metric poses (≥1° parallax, ≤1.5 px reprojection). One scale, the median log ratio of triangulated to model depth, is applied per capture (`--scale capture`). `frame` and `none` are reported for comparison. Tape measurements are never used.
- **Pairing:** the same rule as `ordo map` (`ordo/pairing.py`): raw video sample *k*, decoded by `ordo/video.py` with the MP4 edit list ignored, is frame ID *k*. As a cross-check, offsets −2…2 between sample ordinal and pose ID are voted by how many matches triangulate consistently with the poses. The votes are recorded under `rgb_pairing.cross_check`; a clear winner other than 0 stops the run, because the rule would mis-pair that video.
- **Consistency:** frame *i*'s depth is back-projected into frame *i*+1 and compared with frame *i*+1's depth. The report gives median and p90 in cm. Occlusions are not masked.
- If the capture also has sensor depth, the estimate is compared with it per scale mode. This is evaluation only and never feeds the fit.

## Evidence on the public LiDAR sample (8653a2142b)

Recorded before reconciliation with `ordo map`, when `ordo depth` decoded with OpenCV's default (edit list applied) and paired by a voted offset of +1; the frame pairs are the same as under the current raw-sample rule. `--stride 20` (20 frames, `000020`–`000400`). The estimate was compared with the sample's own LiDAR at the same frame IDs, using confidence-2 pixels only (818k pixels):

| Scale | Median abs. error | p90 | Median relative |
|---|---|---|---|
| model as-is (`none`) | 41.4 cm | 102.7 cm | 18.0 % |
| one fitted scale per capture (`capture`, 0.888) | 37.9 cm | 98.6 cm | 17.1 % |
| per-frame fit (`frame`, 14/20 frames with their own fit) | 32.2 cm | 101.3 cm | 15.3 % |

- The scale fit used 5,206 triangulated samples (log-ratio MAD 0.16). Residuals against the triangulated depths: median 32 cm, p90 106 cm.
- Neighbour consistency (frame *i* reprojected into frame *i*+20): median 39.7 cm, p90 103 cm.
- The model took 17.8 s per frame on an i5-12450H (12 logical cores, 15 GiB). Other jobs were running and the 1-minute load average was about 30, so this is not a clean benchmark.

This is too coarse for centimetre measurements. Use it only to fill coverage, and keep the `estimated_monocular` label on everything derived from it.

Pairing finding: with a default decode, frame *i* of this sample matches pose and depth ID *i*+1, not *i*. Triangulation with offset +1 accepted about 5× more matches than offset 0, and their spread against LiDAR was about 4× tighter (MAD 0.04 vs 0.19 of the ratio). The cause is the MP4 edit list: a default decode hides raw sample 0 (411 of 412 samples are presented), so default frame *i* is raw sample *i*+1. With the edit list ignored, as `ordo/video.py` decodes, the offset is 0, which is the rule `ordo map` verifies by image check. Any consumer that pairs default-decoded frame *i* with frame ID *i* is off by one on this sample.

## Not verified

- No real MultiScan export or non-LiDAR Stray export has been processed. The converter was tested only on generated fixtures built from the source-code reading above.
- Whether the ARCore MP4 has the CPU image's resolution and field of view. The converter checks only the aspect ratio.
- Whether jsonl, video and depth stay index-aligned when frames drop. Upstream assumes they do, and so do we. Timestamps are kept, but frames are not matched by them.
- Display-rotation tags: the converter refuses a video with rotation metadata.
- What the metadata JSON contains on devices without the Depth API. The app sets the depth fields inside a block that throws without depth, so the file may be missing or incomplete. Pass `--intrinsics-size`.
- Whether Depth Anything V2 metric outputs axial depth or ray length. Our pipeline assumes axial. The scale fit absorbs a global bias but not the radial pattern.
