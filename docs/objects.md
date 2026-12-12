# Object inventory (`ordo objects`)

Detects objects on sampled RGB frames, localizes each detection in capture-world metres with the paired depth frame and pose, merges sightings of the same physical object into one Object Instance, and writes person-blurred evidence frames for review. It runs on any legacy Stray Scanner export directory with `rgb.mp4`, `depth/`, `odometry.csv` and `camera_matrix.csv`, in the legacy or per-frame-intrinsics format read by `ordo.capture`. Nothing in the command is specific to the pinned sample.

## Setup (once)

```bash
uv sync --locked --python 3.13 --group detect   # CPU torch + ultralytics, pinned in uv.lock
mkdir -p .cache/models
curl -sSfL -o .cache/models/yolo11m-seg.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-seg.pt
sha256sum .cache/models/yolo11m-seg.pt
# eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf
```

`.cache/` is git-ignored. The adapter sets `YOLO_OFFLINE=true` before importing ultralytics, so it never downloads anything or sends usage events during a run. The default checks and CI do not install the `detect` group. Unit tests use a scripted fake detector. Ultralytics is AGPL-3.0, so review that licence before redistributing a build that bundles it.

## Run

```bash
uv run --locked --python 3.13 --group detect python -m ordo objects \
  --capture /path/to/stray-export --output .orchestration/objects-<name>
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--stride` | 5 | detect on frame IDs divisible by N |
| `--min-score` | 0.4 | detector score kept for objects |
| `--person-score` | 0.1 | people at or above this score are blurred (deliberately lower) |
| `--merge-distance-m` | 0.5 | maximum centroid distance for merging same-class sightings |
| `--min-views` | 2 | sampled frames required to report an instance |
| `--max-depth-m` | 5.0 | depth beyond this is ignored |
| `--min-points` | 20 | depth pixels required to localize a detection |
| `--image-size` | 960 | detector input size |
| `--weights` | `.cache/models/yolo11m-seg.pt` | any ultralytics segmentation/detection weights |
| `--no-cloud` | off | skip `context.ply` |

The output directory must be new or empty. Exit 0 means the run completed. It does not mean the inventory meets a target.

## Outputs (all local; never commit)

- `inventory.json` is a scene-v1 manifest (`dataset/schema/scene-v1.schema.json`, loaded by `dataset/scene.py`). Each `objects[]` entry is a supported instance with `id`, `label`, `position_m` (median of per-view centroids), `aabb_m`, `views`, `confidence` (mean score), `localization_spread_m`, `thumbnail`, and `evidence[]`. There is one evidence entry per supporting frame, with `frame_id`, odometry `timestamp_s`, `video_pts_s`, `image`, `sha256`, `review: pending_human_review`, `bbox_px` in evidence-image pixels and `source_bbox_px` in the recorded raster. `inventory` records the pairing rule and its evidence, the detector version and weights digest, the thresholds, excluded single-view candidates, and suspected duplicates.
- `report.json` holds frame counts, detections kept and rejected for missing depth, instances per class, runtime by phase, and the host.
- `frames/frame-NNNNNN.jpg` contains upright evidence frames with the long side at 960 px, written only for frames that support a reported instance. `crops/<id>.jpg` holds the best view of each instance.
- `context.ply` is a sparse coloured cloud (every 4th depth pixel of the sampled frames) for the viewer. Its colours depend on the pairing recorded in `inventory.pairing`.

To view the results, open the viewer (`viewer/`), choose `context.ply`, `inventory.json` and every file in `frames/`, then click a marker or a list entry.

## Method

1. **Pairing:** shared with `ordo map` through `ordo.pairing` and `ordo.video`. Encoded video sample *k*, in presentation order with the MP4 edit list ignored, pairs with frame ID *k*. A default decode hides sample 0 of the pinned sample and shifts every frame by one. The command scores the rule on the same stream it detects on: depth edges are compared with RGB edges at offsets −3 to +3 on every third frame. The resulting `status` (`verified_by_image_check`, `contradicted_by_image_check` or `assumed`), the per-offset means and the win counts go into `inventory.pairing`. Any status other than verified prints a warning.
2. **Upright detection:** phones record a sideways sensor raster. Each frame is rotated by quarter turns so that world +Y (ARKit gravity up), projected into the camera, points up. Detection runs on that view and boxes and masks are mapped back to source pixels.
3. **Localization:** depth pixel (u, v) samples the RGB mask at (u·W/w, v·H/h). This is the integer-indexed scaling `read_capture` uses for intrinsics. The mask is eroded by one depth pixel, and depths outside the median ±max(10 cm, 3 scaled MAD) are dropped. Points are projected with `ordo.projection.project_depth_to_world`. The centroid is the per-axis median and the AABB spans the 5th to 95th percentiles. A detection with too few valid depth pixels is counted as rejected, not localized.
4. **Deduplication:** within one frame, a same-label detection whose mask is at least 80% inside a higher-scoring one is suppressed. Across frames, sightings of the same label are merged by greedy centroid linkage within `merge_distance_m`. A cannot-link rule keeps groups that share a frame apart: two chairs detected in the same frame are two chairs, so neighbours are not merged. Instances seen in fewer than `min_views` sampled frames are excluded and listed under `inventory.unsupported`. Same-label instances closer than 2 × `merge_distance_m` are listed as `suspected_duplicates`. `co_visible: true` means both appeared in one frame, which is evidence that they are two objects. Other pairs may be one object split by localization error or a detector class change and need human review.
5. **Redaction:** before any image is encoded, person detections (box plus 10% margin, plus the mask) are Gaussian-blurred at source resolution. There is no separate face detector, so faces are covered only through person detections. A missed person stays visible. Evidence stays `pending_human_review` until a person checks each exact digest. For export, use `scripts/privacy/stage_to_export.py`, which binds approval to the derivative's SHA-256.

## Limits

- The detector uses COCO classes only, so doors, signage, cabinets and fire extinguishers are not detected. An open-vocabulary detector (YOLO-World/YOLOE) can plug into the same `Detector` seam, but it has not been evaluated.
- Pairing is checked only by the temporal edge test. Spatial RGB/depth registration relies on ARKit's shared field of view.
- Large or partly seen objects (tables, shelves) give view-dependent centroids. `localization_spread_m` shows this.
- No ground-truth inventory exists. Counts are detector-derived and have not been audited.
