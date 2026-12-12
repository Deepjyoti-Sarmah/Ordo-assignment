# Ordo worn-camera walks: joint fisheye SfM (`ordo sfm`)

The Ordo footage is private. Raw video, extracted frames, the COLMAP
database and every output stay in git-ignored directories (`data/`,
`.orchestration/`). Nothing is uploaded. Any image written for the dataset or
viewer passes through the person detector and blur first.

## Run

```bash
uv run --locked --python 3.13 python -m ordo sfm \
  --video data/raw/ordo/Mono.mp4          --layout mono --name mono \
  --video "data/raw/ordo/Stereo GS.mp4"   --layout sbs  --name stereo_gs \
  --video "data/raw/ordo/Stereo RS.mp4"   --layout sbs  --name stereo_rs \
  --vocab-tree data/external/models/vocab_tree_faiss_flickr100K_words32K.bin \
  --person-model data/external/models/yolox_s.onnx \
  --output .orchestration/ordo-run
# metric scale, once Ordo gives the physical baseline:
#   --baseline-m <metres> --baseline-walk stereo_gs
# or from one tape-measured length between two joint SfM points (never estimated):
#   --known-length X1,Y1,Z1,X2,Y2,Z2,METRES
```

Model files (local, not committed):

| File | Source | SHA-256 |
| --- | --- | --- |
| `yolox_s.onnx` | opencv_zoo `object_detection_yolox_2022nov.onnx` | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` (checked at load) |
| `vocab_tree_faiss_flickr100K_words32K.bin` | COLMAP 3.11.1 release asset | not pinned |

Stages reuse their evidence under `<output>/work/` (`frames_<walk>.json`,
`joint.db` + `joint.db.report.json`, `sparse/summary.json`,
`sparse_rig/done.json`). Delete a file to redo its stage. Rerunning with
`--baseline-m` reuses frames, matching and mapping; only scale, dense fusion and
outputs are recomputed.

## Method

1. **Frames.** One sequential decode per video. Each tick of `--rate-hz` (3 Hz
   by default) takes the first sample at or after it. Every image keeps its
   decode ordinal (`frame_id`) and PTS. SBS frames are split at half width.
   The left and right halves share a file name. Every 10th SBS frame is
   checked with ORB matches between halves: rows must agree up to a constant
   mount offset (row IQR ≤ 2% of height), and disparities must spread
   (IQR ≥ 0.5 px).
2. **Features and matching.** Each physical camera (`mono`, `stereo_gs/left`,
   `stereo_gs/right`, `stereo_rs/left`, `stereo_rs/right`) gets one shared
   OPENCV_FISHEYE camera. Its initial focal assumes an equidistant 150°
   horizontal FOV. SIFT extraction is capped at 4096 features. Pairs are
   explicit:
   - frames i+1…i+8 and i+16/32/64/128 within each camera;
   - left i ↔ right i−1…i+1;
   - vocabulary-tree retrieval (15 images) for every second mono/left image
     across all walks, which gives loop closure and cross-walk links.

   There is no exhaustive matching.
3. **Mapping.** COLMAP incremental mapping runs on all walks together, so
   every registered image ends up in one coordinate frame (Part F alignment).
   Focal and fisheye coefficients are refined; principal points are fixed.
4. **Stereo rig.** The per-frame L→R poses from the unconstrained model give
   the baseline in SfM units and its spread. They also initialise
   `pycolmap.apply_rig_config`, and one bundle adjustment then enforces a
   single L→R pose per rig. COLMAP cannot map a rig whose extrinsics are
   unknown, so this two-pass route is required.
5. **Scale.** The scale is UNKNOWN unless `--baseline-m` or `--known-length`
   is supplied. All lengths are then SfM units (`x_sfm`, `path_sfm`).
6. **Dense map.** `cv2.fisheye.stereoRectify` runs with the refined intrinsics
   and the rig L→R pose, followed by StereoSGBM (3-way, block 5, 96
   disparities, LR check). Pixels with disparity under 3 px are dropped,
   which caps range at f·B/3. People are detected on the rectified left image
   and excluded. Points are voxel-fused (`ordo.fusion`; voxel = 0.2 × baseline)
   with the left-view SfM pose, and voxels need support from ≥2 frames.
7. **Output frame and plan.** A floor plane is fitted scale-free on the joint
   dense cloud. Thresholds are relative to the median camera height, and
   declared up is the cameras' mean image-up axis. Outputs are rotated so
   that +Z is the floor normal and the floor is at z = 0. With metric scale,
   `ordo.floor.fit_floor` is also run. The plan comes from
   `ordo.topdown.render_top_down`.

## Results

See the run report (`.orchestration/ordo-run/joint/report.json`). The numbers
below are copied from it.

### Run of 2026-12-12/13

Hardware: i5-12450H, 12 logical cores, 15.3 GiB RAM, CPU only, pycolmap 4.2.1. The machine
was shared with other jobs (load average 8–38), so every runtime is an upper bound. Sampling
was 3 Hz.

| Stage | Runtime |
| --- | --- |
| Frame extraction (3 walks) | ~3 min |
| SIFT on 2,173 images | 17.0 min |
| Explicit-pair matching (27,353 pairs) | 27.0 min |
| Retrieval matching (644 queries × 15) | 24.1 min |
| Incremental mapping (after bounding global BA; an earlier attempt with default BA frequency was abandoned at 300 frames) | 206.8 min |
| Rig bundle adjustment | 11.9 min |
| Dense SGBM, fusion and person masking (444 stereo frames) | 4.2 min |

Feature extraction and matching produced 30,971 verified pairs.

**Registration: one joint model, every image registered.**

| Walk / camera | Registered / sampled | Mean reprojection error (px), unconstrained → rig-constrained |
| --- | --- | --- |
| mono | 399 / 399 | 1.17 → 1.19 |
| stereo_gs left / right | 431 / 431 each | 1.04 / 1.03 → 1.17 / 1.16 |
| stereo_rs left / right | 456 / 456 each | 1.30 / 1.27 → 1.73 / 1.72 |

Joint model: 2,173 / 2,173 images and 581k points after outlier filtering, mean reprojection
error 1.17 px, mean track length 6.3. The unconstrained model, before the rig, had 593k points
at 1.00 px. All three walks are in one coordinate frame: GS and RS images register into the
same model as the mono walk, through retrieval matches across walks. Path lengths agree to
within 8%: mono 44.8, GS 45.2 and RS 48.4 SfM units.

**Stereo L→R (SfM units).**

| Rig | Baseline (median of per-frame poses, unconstrained) | Spread | Rig value | Relative rotation | Right-camera direction in left frame |
| --- | --- | --- | --- | --- | --- |
| GS | 0.0540 | IQR 0.0075, relative MAD 6.9%, rotation 0.14° median / 0.29° p90, direction 1.1° | 0.0517 | 1.2° | (+0.99, +0.07, −0.10) |
| RS | 0.0375 | IQR 0.0157, relative MAD 19.8%, rotation 1.35° / 1.88°, direction 32° | 0.0371 | 7.9° | (+0.95, +0.24, −0.18) |

In both rigs the labelled right view really is on the right (+X). The halves are not swapped.
The RS split check shows negative raw disparity (98% of matches). That comes from the 7.9°
relative rotation (a toed-out mount), not from a swap.

The GS/RS baseline ratio in the shared SfM frame is 1.40. This is a consistency check to
run once Ordo gives both physical baselines.

**Scale:** UNKNOWN. No baseline or measured length was supplied, so no length is in metres.

**Dense.** This uses the rig-constrained model: fisheye-rectified 856×480 pinhole at the left
focal, SGBM, and every second frame.

| Walk | Rectified-row check (median of per-frame median \|dy\|) | Fused voxels (≥2 frames) | Back-projected points | Person pixels excluded |
| --- | --- | --- | --- | --- |
| GS | 0.53 px (p90 1.73) | 3.56 M | 64.7 M | 2.50 M |
| RS | 2.88 px (p90 5.04) | 1.10 M | 39.5 M | 2.21 M |

The joint cloud has 5.44 M voxels at 0.0089 SfM units. The mono walk has no stereo, so its
cloud is the 168k SfM points it observes.

**Floor:** supported. Normal 1.1° from declared up; 2.0% of points lie within the band.
Median camera height is 0.70 SfM units, with 30% spread.

**Loop drift:** not measurable. For each walk the first frame was matched against every frame
in the last 15% of that walk. The best results were 31 (mono), 28 (GS) and 12 (RS) RANSAC
inliers, all below the 60-inlier threshold, so no walk was verified to return to its start.
The start–end gaps (10.7, 7.0 and 6.7 SfM units) are therefore not drift.

**GS vs RS (hardware feedback).** Both rigs register 100% of frames. Compared with GS, RS has:

- higher reprojection error: 1.30 vs 1.04 px unconstrained, and 1.73 vs 1.17 px once one
  L→R pose is enforced;
- 3× the per-frame L→R baseline scatter (relative MAD 19.8% vs 6.9%; RMS of the right-camera
  offset 0.029 vs 0.0085);
- 10× the rotation scatter (1.35° vs 0.14°);
- 5× worse rectified-row alignment (2.9 vs 0.5 px).

The extra error appears precisely when a single rigid L→R pose is imposed. That is the
signature of the two RS sensors not seeing the same instant (rolling-shutter skew and/or
unsynchronised exposure). However, fitting a constant time offset between the halves did not
explain it: the residual dropped by less than 1%. The cause is therefore not pinned down.

The RS mount is also toed by 7.9° and offset about 19 px vertically between the halves,
against 1.2° and about 6 px for GS. The RS dense cloud is correspondingly thinner and less
reliable.

**Blurred frames.** The reference view of every sampled frame is written to
`<walk>/frames/`, 1,286 images in total. 624 person boxes were blurred: 260 mono, 182 GS
and 182 RS. This is automatic and not yet human-reviewed.

### Not verified

- Absolute scale.
- Pose accuracy against ground truth.
- Loop drift, because no walk was verified to return to its start.
- Person-detection recall. The blur was not human-reviewed.
- Floor identity. Up comes from the camera image-up axes.
- Whether the joint frame is free of slow drift between walks. Only path-length agreement and
  shared retrieval registrations support it.
