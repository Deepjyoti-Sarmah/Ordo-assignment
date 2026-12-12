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

RESULTS_PLACEHOLDER
