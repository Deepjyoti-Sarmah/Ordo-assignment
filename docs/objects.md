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

- `inventory.json` is a scene-v1 manifest (`dataset/schema/scene-v1.schema.json`, loaded by `dataset/scene.py`). Each `objects[]` entry is a supported instance with `id`, `label`, `position_m` (median of sighting centroids; for a shelving run, the centre of its union box), `aabb_m` (median of per-view bounds; for a run, the union of its sections' boxes), `views` (distinct supporting frames), `confidence` (mean score), `localization_spread_m` (for a run, the largest section spread), `thumbnail`, and `evidence[]`. There is one evidence entry per sighting (a shelving run can have multiple in one frame), with `frame_id`, odometry `timestamp_s`, `video_pts_s`, `image`, `sha256`, `review: pending_human_review`, `bbox_px` in evidence-image pixels and `source_bbox_px` in the recorded raster. `inventory` records the pairing rule and its evidence, the detector version and weights digest, the thresholds, excluded single-view candidates, and suspected duplicates.
- `report.json` holds frame counts, detections kept and rejected for missing depth, instances per class, the duplicate audit, runtime by phase, and the host.
- `frames/frame-NNNNNN.jpg` contains upright evidence frames with the long side at 960 px, written only for frames that support a reported instance. `crops/<id>.jpg` holds the best view of each instance.
- `context.ply` is a sparse coloured cloud (every 4th depth pixel of the sampled frames) for the viewer. Its colours depend on the pairing recorded in `inventory.pairing`.

To view the results, open the viewer (`viewer/`), choose `context.ply`, `inventory.json` and every file in `frames/`, then click a marker or a list entry.

## Method

1. **Pairing:** shared with `ordo map` through `ordo.pairing` and `ordo.video`. Encoded video sample *k*, in presentation order with the MP4 edit list ignored, pairs with frame ID *k*. A default decode hides sample 0 of the pinned sample and shifts every frame by one. The command scores the rule on the same stream it detects on: depth edges are compared with RGB edges at offsets −3 to +3 on every third frame. The resulting `status` (`verified_by_image_check`, `contradicted_by_image_check` or `assumed`), the per-offset means and the win counts go into `inventory.pairing`. Any status other than verified prints a warning.
2. **Upright detection:** phones record a sideways sensor raster. Each frame is rotated by quarter turns so that world +Y (ARKit gravity up), projected into the camera, points up. Detection runs on that view and boxes and masks are mapped back to source pixels.
3. **Localization:** depth pixel (u, v) samples the RGB mask at (u·W/w, v·H/h). This is the integer-indexed scaling `read_capture` uses for intrinsics. The mask is eroded by one depth pixel, and depths outside the median ±max(10 cm, 3 scaled MAD) are dropped. Points are projected with `ordo.projection.project_depth_to_world`. The centroid is the per-axis median and the AABB spans the 5th to 95th percentiles. A detection with too few valid depth pixels is counted as rejected, not localized.
4. **Deduplication:** within one frame, a same-label detection whose mask is at least 80% inside a higher-scoring one is suppressed. Across frames, sightings of the same label are merged by greedy centroid linkage within `merge_distance_m`. A cannot-link rule keeps groups that share a frame apart: two chairs detected in the same frame are two chairs, so neighbours are not merged. The shelving-run pass below follows centroid linkage. Only then are instances with fewer than `min_views` distinct sampled frames excluded and listed under `inventory.unsupported`. Same-label instances at or within 2 × the effective association distance are listed as `suspected_duplicates`. `co_visible: true` means both appeared in one frame, which is evidence that they are two objects. Other pairs may be one object split by localization error or a detector class change and need human review.
5. **Redaction:** before any image is encoded, person detections (box plus 10% margin, plus the mask) are Gaussian-blurred at source resolution. There is no separate face detector, so faces are covered only through person detections. A missed person stays visible. Evidence stays `pending_human_review` until a person checks each exact digest. For export, use `scripts/privacy/stage_to_export.py`, which binds approval to the derivative's SHA-256.

## Limits

- The default COCO detector does not have door, store signage or fire extinguisher classes. The store vocabulary uses a different detector (see below); a mapping does not guarantee the detector will find that class.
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
  classes). It maps detector names to work-relevant labels: shelf section,
  fridge/freezer, fire extinguisher, shopping cart, shopping basket, door,
  exit, sign, label/price tag, produce crate, produce display, checkout,
  beverage, milk and alternatives, bakery goods, packaged food and packaged
  goods (`ordo/vocabulary.py`). For example, `doorplate` maps to `sign`,
  `label` to `label/price tag`, `exit` to `exit`, and `snack` and `cereal` to
  `packaged food`. These are categories, not SKU identities. The pinned
  weights expose `label` and `exit`, not the more specific `price label`
  or `exit sign` aliases accepted by the map. `--vocabulary coco`
  (yolo11m-seg) remains the fallback. Prompted
  open-vocabulary text was not used, because it needs an unpinned tokenizer
  install.
- **Privacy.** With any vocabulary other than coco, people found by
  `--person-weights` (COCO yolo11n-seg) are blurred as well as the primary
  model's people. On the benchmark, the store model missed people that COCO
  found. Blurring happens in memory before any JPEG is encoded.

### Shelving runs and duplicate audit (T4)

`ordo.shelving` owns the rule. `ordo objects` applies it in both capture mode
and walk mode (`--walk`), inside the shared writer: after same-frame
suppression and cross-frame association, before the `min_views` support
filter, the duplicate audit and the write of `inventory.json`.

**Rule.** Only boxes of the **same** structural label (`shelf section`,
`shelf`, `fridge/freezer`, `fridge`) can join. Two boxes link when:

- their vertical (up-axis) extents overlap by at least half the shorter one,
  which keeps stacked fixtures apart;
- their floor footprints overlap, or the Euclidean gap between the two
  footprint rectangles is at most `shelving_max_gap`. The gap is measured in
  any horizontal direction, so sections end to end along a diagonal shelf
  merge like axis-aligned ones;
- for each box whose footprint is elongated (longer horizontal span at least
  1.5 × the shorter), the offset between the footprint centres lies along
  its long axis, or sideways by at most `shelving_max_gap`. This keeps
  back-to-back faces apart when their footprints touch.

Links are applied nearest centroids first. A link joins two runs only if every
member centroid stays within `shelving_max_thickness` of the least-squares line
through the run's centroids in the floor plane. A shelving run is straight, so
a collinear chain A–B–C becomes one run even when A and C are far apart. An
L-shaped chain stops at its corner. Parallel shelves across an aisle stay
apart: on clean boxes the aisle exceeds the gap, and on inflated boxes the
centroids fail the line test once a run has three members.

A run is a distinct type, `ordo.shelving.ShelvingRun`, not an
`ObjectInstance`. `ObjectInstance` still promises at most one sighting per
frame. A run keeps every member sighting, including several from one frame,
because adjacent sections are routinely detected together. Its `frame_ids` (and
`views`) count each frame once. `aabb_m` is the union of the section boxes,
`position_m` is that box's centre, and `localization_spread_m` is the largest
section spread. The inventory writer accepts `ObjectInstance | ShelvingRun`.
Movable classes never enter this pass.

**Units and how the tolerances are set.** Nominal values are
`shelving_max_gap` = **0.25 m** (from the spec) and `shelving_max_thickness` =
**0.5 m** (`RunTolerances.nominal`):

- Capture mode and metric walks use these in metres.
- Scale-unknown walks (`ordo objects --walk`, SfM units) need a scale
  assumption. If the walk frame is floor-aligned (`floor z = 0` in the ledger
  `world`), the median camera height above the floor, from all registered
  frames in the ledger, is taken to be **1.4 m**. Units per metre are then
  median camera height ÷ 1.4, and both tolerances are scaled by that factor.
  This is a nominal scale, not a measurement: a 10% error in the assumed
  height is a 10% error in both tolerances.
- If the walk frame is not floor-aligned, the walk's association distance is
  taken to be the metric 0.5 m default instead.

The effective values are recorded at `inventory.thresholds.shelving_max_gap`
and `shelving_max_thickness`, and the rule appears in `unavailable[]`.

**Duplicate audit.** `report.json` → `duplicate_audit` records the effective
association `merge_distance`, the `class_histogram` of supported instances,
and `same_class_pairs_below_merge_distance`. That count is the number of
unordered same-label pairs whose centroid distance is strictly less than the
threshold, after both merges and the support filter. Zero is the target, not a
gate. The wider `inventory.suspected_duplicates` list (pairs within 2 × the
association distance, with co-visibility) is still written for review.

**Changed after seeing a result.** The first version of this rule had no
thickness test: runs were the plain connected components of the pairwise
links. On the real walks it chained 71 of 77 mono sections (and 31/49
stereo_gs, 35/39 stereo_rs) into one run spanning most of the store. The cause
is that walk-mode section boxes are inflated: they span the 5th–95th
percentiles of cloud points inside the mask, including background behind the
shelf. Median mono section footprint is 2.36 × 2.14 SfM units (about 5.3 ×
4.8 m nominal), and 722 of 2926 same-label pairs overlap. I added the
centroid-line test and its 0.5 m nominal value after that result. I tried 0.3,
0.5 and 0.75 m on the same data and chose 0.5 m as a shelf-depth-sized
tolerance. The real-data numbers below therefore are not a blind test of the
rule.

#### Real-walk result without rerunning the detector

`scripts/remerge_inventory.py` applies the same `shelving_run_groups` rule and
the duplicate audit to an existing `inventory.json`. It uses the stored
`aabb_m` and `position_m` and writes a new `inventory.json` and
`duplicate_audit.json`. No image is copied. Evidence `image` and `thumbnail`
paths stay relative to the source inventory's directory, which is recorded as
`inventory.shelving_remerge.evidence_root`. Each output object lists its
`source_ids`. A run takes the thumbnail of the member that holds its
best-scoring evidence. Unlike the in-pipeline pass, only supported objects are
available, so unsupported single-view sections cannot bridge two runs. The
stored boxes are already medians of per-view bounds.

```sh
O=/home/deepjyoti/Documents/Assigment/Ordo-assignment/.orchestration
for w in mono stereo_gs stereo_rs; do
  uv run --locked python -m scripts.remerge_inventory \
    $O/objects-$w/inventory.json \
    --output $O/score-gaps/object-instances/$w \
    --trajectory $O/ordo-run/$w/trajectory.csv
done
```

Each run took 0.3–0.4 s of wall time. Scale comes from the median `z_sfm` of
every registered camera in the walk's `trajectory.csv` (399, 431 and 456
cameras), taken to be 1.4 m:

| Walk | Median camera z (SfM) | Units/m | `max_gap` | `max_thickness` | Association distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| mono | 0.6220 | 0.4443 | 0.111 | 0.222 | 0.222 |
| stereo_gs | 0.7433 | 0.5309 | 0.133 | 0.265 | 0.076 |
| stereo_rs | 0.7144 | 0.5103 | 0.128 | 0.255 | 0.061 |

Class histograms (supported instances) before → after:

| Walk | shelf section | fridge/freezer | shopping basket | shopping cart | fire extinguisher | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mono | 77 → 19 | 2 → 2 | 3 → 3 | 1 → 1 | 1 → 1 | 84 → 26 |
| stereo_gs | 49 → 15 | – | 1 → 1 | – | – | 50 → 16 |
| stereo_rs | 39 → 8 | – | 1 → 1 | 1 → 1 | – | 41 → 10 |

Duplicate counts before → after:

| Walk | Audit: same-class pairs < association distance | `suspected_duplicates` (≤ 2 × distance) | of which not co-visible |
| --- | ---: | ---: | ---: |
| mono | 0 → 0 | 35 → 1 | 35 → 1 |
| stereo_gs | 0 → 0 | 11 → 0 | 11 → 0 |
| stereo_rs | 0 → 0 | 10 → 0 | 10 → 0 |

The strict audit was already 0 before the merge, because association had
merged every same-label pair inside its own distance. The wider suspect list
is what the run merge clears. The largest runs have 11 members (mono), 12
(stereo_gs) and 12 (stereo_rs). Their union boxes are large: up to about 14 ×
16 m nominal on mono. Those boxes are envelopes of inflated section boxes, not
fixture outlines.

These inventories predate the expanded store vocabulary. They still have only
2–5 classes, so the "at least 5 work-relevant classes" target needs the
orchestrator's detector rerun.

#### Verification

Commands run from the ticket worktree with Python 3.13.11 (wall time):

| Command | Time | Result |
| --- | ---: | --- |
| `uv run --locked ruff check` | 0.07 s | Passed |
| `uv run --locked ruff format --check` | 0.07 s | Passed |
| `uv run --locked pyright` | 33 s | 0 errors, 0 warnings |
| `uv run --locked python -m unittest discover -s tests` | 73 s | 194 passed |

Synthetic tests in `tests/test_objects.py`, `tests/test_walk_objects.py` and
`tests/test_remerge_inventory.py` cover:

- the review's diagonal repro: +Z up, (0,0,0)–(2,2,1.5) and
  (1.75,1.75,0)–(3.75,3.75,1.5) give one run;
- a diagonal pair about 0.2 m apart, and axis-aligned pairs with +Z and +Y up;
- a transitive A–B–C chain;
- two three-section runs across a 1.2 m aisle staying separate;
- back-to-back faces;
- inflated boxes forming one run in a line and splitting at an L corner;
- the `ShelvingRun` contract: one frame counted once, all sightings kept, and
  rejection of a single-section or mixed-label run;
- the camera-height scale;
- the audit, including the serialized `report.json` `duplicate_audit` in the
  existing end-to-end capture test;
- end-to-end merges of co-visible sections in capture mode and walk mode;
- the remerge script.

**Not verified:**

- No detector was run and no real video was processed.
- Whether the merged real-walk runs match physical shelving is unknown. No
  evidence was reviewed, and no ground-truth fixture map exists.
- The 1.4 m camera height is an assumption.
- With near-square inflated boxes, a two-member run cannot be told apart from
  two sections facing each other across an aisle. The line test needs at least
  three members, so some two-member runs may join opposite faces.


## Supermarket rerun with the expanded vocabulary and shelving runs

Command per walk (`O=.orchestration`): `uv run --locked --group detect python -m ordo objects --walk $O/ordo-run/<walk> --output $O/objects-v2/<walk> --vocabulary store --image-size 640 --stride 2 --min-score 0.1`. Wall times: mono 8 min, stereo_gs 15 min, stereo_rs 13 min, all exit 0 (CPU, sharing the machine with two analysis jobs).

| Walk | All objects (classes) | Confidence ≥ 0.25 (classes) | Breakdown ≥ 0.25 | Same-class pairs below merge distance |
|---|---|---|---|---|
| mono | 132 (10) | 38 (6) | 29 shelf, 4 basket, 2 fridge/freezer, 1 cart, 1 fire extinguisher, 1 beverage | 58 |
| stereo_gs | 116 (5) | 27 (3) | 22 shelf, 4 beverage, 1 basket | 23 |
| stereo_rs | 42 (4) | 31 (3) | 29 shelf, 1 cart, 1 basket | 0 |

Most of the extra objects are `beverage` (80 on mono, 82 on stereo_gs) at confidence 0.12–0.19, typically seen in 2 frames. They are likely real drinks on shelves but are unreviewed; nearby pairs are kept apart when they appear in the same frame, which is why the audit's below-merge-distance count is high on those walks. The 0.25 cut is a reporting threshold chosen after seeing these results, not a pipeline setting. Not verified: detector precision or recall, and whether merged shelf runs match real shelving.
