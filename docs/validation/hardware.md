# Hardware evidence from the Ordo walks

This note backs the write-up's hardware recommendations (Part D, "2. Hardware
feedback") with measurements from Ordo's own footage. It reuses the joint SfM
run described in [the Ordo walk SfM note](../capture/ordo-walk-sfm.md) and does
not redo its rig and GS-vs-RS numbers; those are cited from there.

## Run

```bash
OMP_NUM_THREADS=4 uv run --locked python -m scripts.benchmark.hardware_evidence \
  --run .orchestration/ordo-run --videos data/raw/ordo \
  --output .orchestration/score-gaps/hardware
```

Runtime: about 1.7 min on the shared i5-12450H (4 threads). Outputs, both
git-ignored: `hardware_evidence.json` (every number below) and `per_frame.csv`
(one row per sampled image, 2,173 rows). The script reads the raw videos only
through `ffprobe`/`ffmpeg` pipes and reads the sampled frames already under
`.orchestration/ordo-run/work/images`. It writes no images.

## Inputs and units

- Poses: each walk's `ledger.json` (camera-to-world, floor-aligned output
  frame, sampled at 3 Hz). All three walks share one SfM frame and one scale.
- Residuals and features: the rig-constrained COLMAP model
  (`work/sparse_rig`, 2,173 images, 592k points).
- **Nominal metres** = SfM units × 1.4 m / median camera z. The median camera z
  over all walks is 0.694 units, so 1 unit ≈ 2.02 nominal m. The 1.4 m worn
  height is an assumption, not a measurement, and every nominal-metre value
  inherits it.
- Motion: central differences over neighbouring 3 Hz samples (±333 ms). This
  smooths out short head turns, so peak rates are underestimated.

## 1. Timing and metadata

Method: `ffprobe` per-packet PTS for the video stream, and stream listings. Each
video was also decoded through an `ffmpeg` pipe at 80 px width (gray) to find
identical consecutive frames.

| Walk | Frames | Duration (s) | Nominal fps | Interval std (ms) | Interval min–max (ms) | Gaps > 1.5× | Duplicate frames | Streams |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mono | 3,981 | 132.7 | 30.000 | 0.028 | 32.99–33.57 | 0 | 0 | H.264 video, AAC audio |
| Stereo GS | 4,309 | 143.6 | 30.000 | 0.027 | 32.30–34.38 | 0 | 0 | H.264 video, AAC audio |
| Stereo RS | 4,560 | 152.0 | 30.000 | 0.038 | 32.39–33.81 | 0 | 0 | H.264 video, AAC audio |

- All three files are constant frame rate. No interval deviates from 33.33 ms
  by more than 10%, no frames are dropped, and no two consecutive decoded
  frames are identical: none differ by less than 0.25 gray levels at 80 px
  width.
- There is **no IMU, GPS, timecode or other metadata stream**. Each file holds
  exactly one video and one audio stream.
- The stereo halves are one side-by-side encoded frame, so they share one PTS
  by construction. The container cannot show whether the two sensors were
  exposed at the same instant.

Not verified: these are muxer timestamps. They say nothing about exposure
start, exposure length or sensor-clock jitter.

## 2. Motion blur against motion

Method: sharpness is the variance of the 3×3 Laplacian of each sampled frame,
per view, on the grayscale JPEG. Camera speed (nominal m/s) and angular speed
(deg/s) come from SfM poses. Absolute Laplacian variance depends on sensor,
ISP sharpening, resolution and JPEG quality, so walks are compared only on
**relative sharpness**: each frame divided by its view's median. A frame
counts as blurred when its relative sharpness is below 0.5. "Turning" means
the top quartile of angular speed in each walk (≥ 24, 26 and 19 deg/s for
mono, GS and RS).

Motion (pose samples):

| Walk | Speed median / p90 (nominal m/s) | Angular speed median / p90 / p99 (deg/s) |
| --- | --- | --- |
| Mono | 0.69 / 0.92 | 11.9 / 39.8 / 78.6 |
| Stereo GS | 0.66 / 0.99 | 11.9 / 40.8 / 78.7 |
| Stereo RS | 0.69 / 0.99 | 10.3 / 33.0 / 62.7 |

Sharpness:

| View | Spearman ρ, sharpness vs speed | Spearman ρ, sharpness vs angular speed | Relative sharpness at <15 / 15–30 / 30–60 / 60–90 / ≥90 deg/s | Blurred frames: all / turning / not turning |
| --- | --- | --- | --- | --- |
| Mono | −0.25 | −0.46 | 1.13 / 0.91 / 0.71 / 0.67 (n=9) / 0.31 (n=3) | 6.8% / 16.0% / 3.7% |
| GS left | −0.06 (p=0.23) | −0.37 | 1.04 / 0.98 / 0.82 / 0.76 (n=5) / 0.83 (n=4) | 0.7% / 1.9% / 0.3% |
| GS right | −0.21 | −0.19 | 1.04 / 1.01 / 0.96 / 0.76 (n=5) / 0.90 (n=4) | 0.5% / 0.9% / 0.3% |
| RS left | +0.12 | −0.42 | 1.04 / 0.87 / 0.83 / 0.84 (n=8) / – | 3.1% / 4.4% / 2.6% |
| RS right | +0.12 | −0.42 | 1.06 / 0.88 / 0.84 / 0.78 (n=8) / – | 2.9% / 4.4% / 2.3% |

All correlations have p < 10⁻⁴ unless shown.

- Blur follows **rotation, not walking speed**. Every view loses sharpness
  with angular speed (ρ −0.19 to −0.46). Against linear speed, the correlation
  is weak, absent or positive. Relative sharpness by speed bin stays between
  0.88 and 1.23 in every view.
- Mono blurs most: at 30–60 deg/s its median frame keeps 71% of its median
  sharpness, and 16% of its turning frames count as blurred.
- GS is not blurrier than RS. GS has fewer blurred frames (0.5–0.7% against
  2.9–3.1%) and similar sharpness loss at 30–60 deg/s. These are different
  walks and sensors, so this is not a controlled comparison.

**Exposure time: not derivable.** Laplacian variance falls with blur length,
but the rate depends on scene texture, so no exposure can be read from it. The
smear an exposure *would* cause can be computed: angular speed × focal length.

| View (focal px) | Smear per ms of exposure at angular p50 / p90 / p99 (px) | Smear for 4 ms at p90 / p99 | Smear for 16 ms at p90 / p99 |
| --- | --- | --- | --- |
| Mono (586) | 0.12 / 0.41 / 0.80 | 1.6 / 3.2 px | 6.5 / 12.9 px |
| GS (281) | 0.06 / 0.20 / 0.39 | 0.8 / 1.5 px | 3.2 / 6.2 px |
| RS (271–274) | 0.05 / 0.16 / 0.30 | 0.6 / 1.2 px | 2.5 / 4.8 px |

The 3 Hz rates underestimate short peaks, so real smear can be larger. Smear
from translation is not included.

## 3. Rolling-shutter evidence

Method: each triangulated observation is reprojected with its rig-constrained
pose and refined camera. The residual is projected minus observed pixels. Two
tests follow.

- **Residual against angular speed.** Per image, take the mean residual and
  bin it by angular speed.
- **Row skew.** Per image, fit the horizontal residual against row position.
  The slope `b_x` is the shift from top to bottom of the frame, in px. A
  rolling shutter with readout time T, seen by a global-shutter model during
  yaw ω, gives `b_x ≈ f·ω·T`. Regressing `b_x` on `f·ω_yaw` across frames
  therefore estimates T. The same is done for the vertical residual against
  pitch.

A global-shutter camera should show slope ≈ 0. Bundle adjustment can absorb
part of a row shear into the pose (a small roll), so any T found here is a
lower bound and only an order of magnitude.

| View | Per-image reprojection median (px) | Median residual at <15 / 15–30 / 30–60 / 60–90 deg/s (px) | Row skew vs yaw: implied T ± s.e. (ms), r, p | Row skew vs pitch: T (ms), r |
| --- | --- | --- | --- | --- |
| Mono | 1.18 | 1.09 / 1.23 / 1.32 / 1.47 | **3.7 ± 0.3**, r=0.47, p<10⁻²² | 4.7, r=−0.21 |
| GS left | 1.17 | 1.15 / 1.17 / 1.27 / 1.28 | 0.4 ± 0.2, r=0.08, p=0.08 (null) | 0.3, r=0.01 (null) |
| GS right | 1.16 | 1.14 / 1.14 / 1.24 / 1.31 | −0.3 ± 0.2, r=−0.07, p=0.14 (null) | 1.3, r=−0.08 (null) |
| RS left | 1.96 | 1.92 / 2.09 / 2.21 / 2.22 | **6.7 ± 0.9**, r=0.32, p<10⁻¹¹ | 11.9, r=−0.11 |
| RS right | 1.97 | 1.90 / 2.15 / 2.18 / 2.31 | **3.5 ± 1.0**, r=0.17, p<10⁻³ | 12.5, r=−0.13 |

- The row-skew test separates the shutters. GS shows no skew against yaw
  (|T| ≤ 0.4 ms, not significant). RS shows a significant skew in both halves.
  The mono camera does too (3.7 ms), so it is very likely a rolling-shutter
  sensor as well.
- The two RS halves disagree (6.7 against 3.5 ms; the s.e. is about 1 ms).
  That fits two sensors that do not read out in lockstep, but this test cannot
  prove it.
- Residuals grow with angular speed in every view, GS included (+11–15% from
  <15 to 60–90 deg/s). Growth alone is therefore not RS-specific. Most of the
  RS excess is present **even when the camera is nearly still**: 1.9 against
  1.15 px below 15 deg/s. That excess does not come from motion. It matches
  the SfM note's finding that a constant time offset explains less than 1%,
  and its 7.9° RS mount toe-in.
- Pitch-based estimates are weak (|r| ≤ 0.21) and are not used.

Cited, not re-measured (from the SfM note): RS against GS is 1.73 against
1.17 px rig-constrained reprojection, 1.35° against 0.14° per-frame L→R
rotation scatter, a 2.9 against 0.5 px rectified-row residual, 1.10 M against
3.56 M dense voxels, and 7.9° against 1.2° relative rotation.

## 4. Fisheye coverage

Method: every triangulated observation in the rig model is transformed into its
camera frame. It counts as outside a **centred pinhole crop of 90° HFOV**
(same aspect as the image) when it lies behind the camera or beyond
tan(45°) horizontally or tan(45°)·H/W vertically. A 3D point "never inside"
means none of that view's observations of it fall in the crop. "Turning" means
the top quartile of angular speed. The fisheye HFOV is solved from each
refined OPENCV_FISHEYE model across the centre row.

| View | Model HFOV | Observed \|horizontal angle\| p90 / p99 | Observations outside 90° crop | Median per frame outside: turning / not | 3D points never inside crop | Observations per frame median (p10): full → crop | Frames < 100 features: full → crop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mono (1280×720) | 139° | 56° / 69° | 30.6% | 26% / 30% | 17.4% | 2,337 (1,442) → 1,643 (1,037) | 0 → 1 |
| GS left (856×480) | 158° | 67° / 78° | 54.1% | 53% / 52% | 48.0% | 1,402 (929) → 677 (408) | 0 → 2 |
| GS right | 158° | 67° / 78° | 54.3% | 53% / 53% | 48.7% | 1,373 (915) → 660 (409) | 0 → 2 |
| RS left | model folds before the edge | 56° / 78° | 41.0% | 40% / 39% | 38.8% | 1,534 (828) → 950 (411) | 2 → 12 |
| RS right | model folds before the edge | 60° / 74° | 45.2% | 43% / 42% | 41.9% | 1,607 (851) → 946 (386) | 1 → 11 |

- About half of all GS constraints and 31–45% of the others come from outside
  what a 90° pinhole would see. For GS, 48% of its 3D points are seen only in
  the wide field.
- **Turns do not raise the share.** Turning and straight frames differ by at
  most 4 percentage points, in either direction. "Especially through turns" is
  not supported by this data.
- A 90° crop would rarely starve a frame outright: at most 12 of 456 frames
  (RS) drop below 100 features. The cost is fewer, worse-spread constraints,
  not lost registration at this threshold.
- The self-calibrated RS fisheye models are **not usable to the image edge**.
  Their distortion polynomial folds back before the edge, and 270 RS
  observations (6 left, 264 right) cannot be projected by the refined model.
  That is what a factory calibration would prevent.

## 5. Cost of a one-frame timestamp offset

Method: position error = nominal speed × one frame interval (33.33 ms, from
Section 1). Rotation error = angular speed × 33.33 ms. The table also gives the
lateral shift that this rotation causes at 2 m.

| Walk | Position error median / p90 (nominal cm) | Rotation error median / p90 (deg) | Lateral at 2 m from rotation, median / p90 (cm) |
| --- | --- | --- | --- |
| Mono | 2.3 / 3.1 | 0.40 / 1.33 | 1.4 / 4.6 |
| Stereo GS | 2.2 / 3.3 | 0.40 / 1.36 | 1.4 / 4.8 |
| Stereo RS | 2.3 / 3.3 | 0.34 / 1.10 | 1.2 / 3.8 |

The write-up's "3–7 cm" is high for position alone: the median is 2.2–2.3 cm
and the p90 is 3.1–3.3 cm. With the rotation term for a point 2 m away, the p90
error is about 4–5 cm. All centimetre values depend on the 1.4 m height
assumption; the degree values do not.

## Recommendation → evidence

| # | Write-up recommendation | Supporting number from this footage |
| --- | --- | --- |
| 1 | Record IMU and calibration with the video | No IMU or metadata stream in any file (H.264 + AAC only). Scale is unknown and up came from image axes (SfM note). The self-calibrated RS fisheye model folds before the image edge, with 270 unprojectable observations. |
| 2 | Stamp frames at mid-exposure on the IMU clock | Container PTS are clean (30.000 fps CFR, std ≤ 0.04 ms, 0 drops), so the risk is the sensor-to-IMU offset, not the file. One frame of offset costs 2.2–2.3 cm median and 3.1–3.3 cm p90 (nominal), plus 0.4° / 1.1–1.4° rotation, which is 4–5 cm at 2 m (p90). This replaces "3–7 cm". |
| 3 | Track with the global-shutter pair | GS shows no row skew against yaw (|T| ≤ 0.4 ms, not significant). RS shows 3.5–6.7 ms and mono 3.7 ms. The RS per-image residual is 1.96 against 1.17 px. Cited from the SfM note: 1.73 against 1.17 px, 10× rotation scatter, 5× row residual, a third of the dense voxels, and 7.9° against 1.2°. |
| 4 | Publish the stereo baseline | Indirect only. Scale is unknown without it (SfM note). The GS rig baseline is 0.0517 SfM units, about 10 cm nominal; its per-frame spread is 6.9% relative MAD (SfM note). No new measurement. |
| 5 | Cap exposure near 4 ms | Exposure is **not derivable** from the footage. Blur tracks rotation (ρ −0.19 to −0.46), not walking speed. 16% of mono turning frames are blurred, against 3.7% of the rest. At the p90 / p99 angular rate, 4 ms gives 1.6 / 3.2 px of smear on mono and 0.8 / 1.5 px on GS; 16 ms gives 6.5 / 12.9 px and 3.2 / 6.2 px. The phone-run blur claim is not tested here. |
| 6 | Keep the wide fisheye, and ship its calibration | 54% of GS observations and 48% of GS 3D points lie outside a 90° HFOV pinhole crop (31% / 17% mono, 41–45% / 39–42% RS). There is **no extra benefit in turns**. RS self-calibration is invalid at the edges (see #1). |
| 7 | Consider ToF depth for close range | No evidence from this footage: no depth sensor was used. The claim rests on a separate LiDAR walk that this note does not measure. |

## Verified and not verified

Verified (by running the script on the 2026-12-12/13 run outputs):

- Every number in the tables above, reproduced from `hardware_evidence.json`.
- The metric functions on synthetic cases (`tests/test_hardware_evidence.py`):
  interval drops and VFR, Laplacian sharpness, body-frame yaw and speed, the
  one-frame offset, crop boundaries, fisheye angle inversion and row-skew
  slope.

Not verified:

- Metric scale. Every centimetre and m/s figure assumes a 1.4 m camera height.
- Actual exposure time, sensor readout time and stereo exposure sync. The
  readout figures are regression lower bounds from SfM residuals, not a
  calibration.
- Peak motion. Poses are 3 Hz, so short rotations are smoothed.
- Causality. The GS/RS/mono differences come from three different walks and
  sensors, not a controlled A/B test.
- Pose accuracy against ground truth; the residuals are internal to SfM.
- Whether a 90° pinhole camera would actually fail to register. Only the
  feature counts inside the crop were measured, not a re-run of SfM.
