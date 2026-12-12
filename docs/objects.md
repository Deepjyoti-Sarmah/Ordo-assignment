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

## Pinned sample result (8653a2142b, local run, not audited)

Run on commit `057cfa8` with the defaults (stride 5, yolo11m-seg at 960 px, CPU). Host: 12-core x86_64 Linux, shared with other jobs (load average about 30). Total time was 1819 s, of which 1631 s was detection over 83 frames. On an idle host expect roughly 2.5 s per frame.

- Pairing: `verified_by_image_check`. Offset 0 won 123 of 136 checked frames, with a mean edge correlation of 0.34 against 0.13 at ±1.
- Instances: 32 supported (seen in at least 2 frames) across 11 COCO classes: book 6, bottle 2, chair 11, cup 3, dining table 1, keyboard 1, laptop 2, mouse 2, refrigerator 1, sink 1, tv 2. 16 single-view candidates were excluded and 23 same-class pairs are flagged for review (21 of them co-visible). Two same-frame contained duplicates were suppressed. No people were detected.
- Spot checks of the evidence crops: `cup-01` and `cup-02` are two different paper cups seen together, so they are correct and distinct. `sink-01` is the wall sink, correct. `tv-01` and `tv-02` are two different monitors, correct. `refrigerator-01` is a tall dark cabinet, so the class is **wrong**. `laptop-01` is a tablet with a keyboard cover, so the class is approximate. The six `book` instances are a stacked pile and cannot be confirmed as distinct books. Chair uniqueness (11) has not been audited against the room.

## Supermarket walks (`--walk`, fisheye SfM output)

Input is one walk directory written by `ordo sfm` (`ledger.json` plus
`cloud.ply`). Image names in the ledger resolve under `--images`, which
defaults to `<walk>/../work/images`. Raw frames are read in place and are
never copied.

```sh
# Extra weights (ignored by Git): YOLOE prompt-free and a small COCO model for people.
#   yoloe-11s-seg-pf.pt  292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d
#   yolo11n-seg.pt       55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152
uv run --group detect python -m ordo objects \
  --walk .orchestration/ordo-run/mono --output .orchestration/objects-mono \
  --vocabulary store --image-size 640 --stride 2 --min-score 0.3
```

- **Cameras.** Back-projection uses the ledger's own camera for the view:
  `OPENCV_FISHEYE` (fx, fy, cx, cy, k1..k4, the OpenCV equidistant model),
  `PINHOLE` or `SIMPLE_PINHOLE`. Any other model is rejected. The fisheye
  frames are never treated as pinhole.
- **Depth.** Cloud points are projected into each frame through that
  camera. A z-buffer with 4 px cells keeps the points within 5% (relative)
  of the nearest depth in each cell. Points under the detection mask then
  give a median centroid and a 5–95% box, after a MAD band (at least 5% of
  the median depth) removes background points.
- **Units.** If the ledger's `world` text says `units sfm`, all lengths are
  in SfM units. The merge distance is then 0.12 × the median sighting depth,
  which does not depend on scale, and `--max-depth-m` is not applied. With
  `units m`, `--merge-distance-m` applies. `inventory.json` records
  `units`, `length_units` and the merge rule that was used. The key
  `position_m` keeps its name for schema compatibility, even when the values
  are in SfM units.
- **Upright.** The world is +Z up (read from the ledger), so frames are
  rotated to put +Z at the image top before detection.
- **Vocabulary.** `--vocabulary store` loads YOLOE-11s prompt-free (4585
  classes). Its classes are narrowed to: shelf section, fire extinguisher,
  shopping cart, shopping basket, fridge/freezer, sign, label/price tag,
  door, produce crate, produce display and checkout (`ordo/vocabulary.py`).
  `--vocabulary coco` (yolo11m-seg) remains the fallback. Prompted
  open-vocabulary text was not used, because it needs an unpinned tokenizer
  install.
- **Privacy.** With any vocabulary other than coco, people found by
  `--person-weights` (COCO yolo11n-seg) are blurred as well as the primary
  model's people. On the benchmark, the store model missed people that COCO
  found. Blurring happens in memory before any JPEG is encoded.
