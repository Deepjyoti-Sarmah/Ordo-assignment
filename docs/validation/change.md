# Walk-to-walk change detection (Part F)

```sh
uv run python -m ordo change --walk1 MAP1 --walk2 MAP2 --output OUT \
    [--objects1 OBJ1 --objects2 OBJ2] [--capture1 CAP1 --capture2 CAP2] \
    [--common-frame] [--scale-unknown] [--structural-classes 'shelf,fridge']
```

Use `--common-frame` when the walks already share one frame (a joint COLMAP model, or Bonn's laser frame). The transform is kept at identity. ICP runs only as a diagnostic: its would-be update is reported as `rejected_icp_update_cm`, and `common_frame_suspicious` is set when that update exceeds the uncertainty. Both checkerboard parities score identity residuals with nothing fitted, and uncertainty is their max RMS. `--capture1/--capture2` point at the walks' capture dirs. Visibility then comes from each frame's real depth (min-pooled to 64 px wide) instead of the fused-cloud proxy, which also enables the transient split described below. Captures are metric, so they cannot be combined with `--scale-unknown`. Use `--scale-unknown` for SfM-unit maps. Both walks are then scaled by one **nominal** metres-per-unit factor chosen so walk 1's median camera height above the floor is 1.4 m (a chest-worn prior). With that factor the frozen metric thresholds still apply. Every `*_m`/`*_cm` field is then in nominal metres, and `*_map_units` fields (uncertainty, transform) are exact in map units. The report's `units` block labels which case applies.

**Transients.** Inventory instances of class person/people/pedestrian/human are left out of matching and listed under `transients`. A geometry cluster within a person's extent + 0.5 m, or one that is person-shaped (0.9–2.1 m tall along up, ≤ 1.0 m wide), gets a `transient` reason and does not count as a scene change.

`MAP*` are `ordo map` output dirs. `OBJ*` are `ordo objects` output dirs; leave both out to get geometry-level changes only. `OUT` receives `change_report.json` and `change_report.md`. Only `ordo/walk_outputs.py` reads these formats, and its assumptions are copied into every report.

## Method

1. **Up axis.** For each walk, the up axis is fitted from the dominant surface-normal axis along which the camera path varies least. If that axis lies within 30° of ±Y, it gets the sign with +Y positive, because ARKit and ARCore both define +Y as up. Otherwise the sign points from the cloud toward the cameras.
2. **Registration.** Both clouds are levelled. The yaw search uses 2° steps, refined to 0.5°, and scores each yaw by FFT correlation of top-down height-span images; a vertical histogram gives the height offset. Point-to-plane ICP then runs on 5 cm voxels with correspondence gates of 40/20/10/5 cm. The report gives fitness (share of points within 5 cm), inlier RMSE, and the walk2→walk1 4×4 transform.
3. **Held-out validation.** A 2-fold, 1 m checkerboard in XZ: each fold refits on one parity of both clouds, starting from the coarse estimate, and scores point-to-plane residuals on the other parity. Registration uncertainty = max held-out RMS + max disagreement between the fold and full transforms over the overlap box. This is a conservative figure, not a calibrated sigma.
4. **Objects.** Walk-2 instances are moved into walk 1's frame and matched to walk-1 instances by Hungarian assignment within each class, gated at 2 m. Structural classes contribute localisation noise instead of object decisions (see T3 below). A matched movable pair is `moved` when its displacement exceeds max(3 × uncertainty, 15 cm, 3 × structural p90 when measured), and `unchanged` otherwise. An unmatched movable instance becomes `missing` (or `added`) only when the other walk saw through its location in at least 3 sampled frames, judged from depth buffers rendered from that walk's cloud and poses. If the other walk saw a surface there, the result is `inconclusive` (a likely detection miss). If it saw neither, the result is `not_observed`. When registration fails its gate, every movable object decision is `inconclusive`.
5. **Geometry.** Voxels are 10 cm. Points within 6 cm of each walk's own fitted floor are left out, so a floor object is not absorbed by the other walk's floor. A non-floor voxel counts as changed when no non-floor point of the other walk lies within 1.5 voxels, and the other walk either saw through it in at least 3 frames or, up to 0.5 m above the floor, saw bare floor directly beneath it (the footprint is dropped onto the other walk's floor). Changed voxels are grouped into 26-connected clusters of at least 8 voxels. With per-frame depth, a voxel whose last observed state in its own walk is free, such as a person who walked off, goes into a cluster labelled `transient`. The depth proxy is built from each walk's own fused cloud, so a surface that one walk failed to fuse counts as seen-through space. That is the main source of false clusters.

Frozen decision constants sit in `ordo.change.ChangeThresholds` and are copied into each report. They are engineering defaults, not calibrated values. The original constants other than `negative_control_max_voxels` were set before any real revisit was evaluated. That one was re-frozen after the method changed, and the method changed after the first Bonn result had been seen (see below), so Bonn is not a blind test of the current method.

## Verification

- `tests/test_change.py` builds a ray-cast synthetic room. Walk 2's world is Z-up, yawed 37° and shifted. The test asserts recovery of the transform (< 0.5°, < 3 cm), one `moved` box (80 cm), one `missing` bin in a region walk 2 observed, one `added` cart, one `not_observed` chair in a region walk 2 never viewed, and the unchanged static objects. It also checks the geometry cluster at the removed bin and the adapter formats. `JointSfmFrameTest` covers `--common-frame --scale-unknown` with map units of 2.5 per metre and a walk-2 passer-by. It asserts identity is kept, the nominal scale is 0.4 m/unit (exact only because the synthetic cameras sit at 1.4 m), the box still classifies as moved, and the person is excluded and its cluster labelled transient.
- `scripts/change_selftest.py CAPTURE WORK` is a **registration self-test, not a change result**. It splits one capture into overlapping frame ranges, moves the second range's world by a known yaw and translation, runs `ordo map` on both ranges, then runs `ordo change`. On the public Stray Scanner sample `8653a2142b` (frames 0–259 vs 150–411, 73° yaw, (0.8, −0.3, 1.5) m), the recovered transform was off by 0.36° and 0.8 cm, with fitness 0.73, inlier RMSE 2.2 cm, held-out RMS 1.86/1.86 cm, and uncertainty 2.8 cm. On this static negative control the geometry diff still produced 7 clusters of 9–44 voxels. That is reconstruction disagreement between the two ranges, not change, so `negative_control_max_voxels = 44` was frozen from it before any real revisit was evaluated. The current method gives 57 on the same control (see the Bonn section). Each cluster reports `above_negative_control`. The pieces of one capture share drift and sensor state, so this overstates the accuracy to expect across two real walks.

Not verified: real two-walk accuracy, the visibility proxy on real occlusion, and the detection-dependent object statuses on real inventories.

## Bonn before/after (placing_nonobstructing_box), real data

Command: `ordo change --walk1 before/map --walk2 after/map --common-frame --capture1 before/converted --capture2 after/converted`.

Method change and re-freeze, in order:

1. A first run on Bonn (the previous method, proxy visibility) reported the person carrying the box as the only large cluster and did not report the box.
2. I then changed the method: floor-aware diff, bare-floor evidence, per-frame depth, final-state transients, and identity under `--common-frame`.
3. I reran the static negative control. Its largest non-transient cluster was 57 voxels, so `negative_control_max_voxels` was re-frozen at 57 before Bonn was evaluated again.
4. After seeing that second Bonn output, I fixed one bug: the bare-floor footprint was measured against the wrong walk's floor. The negative control was unchanged at 57, and Bonn was rerun.

Result (frozen thresholds):

- **Registration** under the common frame: held-out RMS 3.6/3.3 cm, uncertainty 3.6 cm. Fitness is 0.24, below the 0.30 gate, because the walks overlap only partly. ICP wanted a 61 cm update; it was rejected and flagged suspicious. This run reported registration as failed. A later rule change (below) stops gating fitness under a common frame; rerun with it, every cluster is identical and only the status reads `pass`.
- **Person:** the 198-voxel `appeared_in_walk2` cluster at y 0.27–1.24 m (x 0.05..0.83, z −3.72..−2.39) is labelled transient, since its last state in walk 2 is free.
- **Box:** a non-transient `appeared_in_walk2` cluster of 54 voxels, centroid (0.09, 0.26, −3.36), AABB x −0.14..0.27, y 0.07..0.31, z −3.71..−2.99. That is about 0.41 × 0.72 × 0.24 m on a floor at y≈−0.06. Back-projecting after-walk depth at the box in frames 648, 680 and 715 gives a top surface at y≈0.27 and a front face at z≈−3.01, x≈0.0–0.03, inside the cluster box. **The box is localised, but 54 ≤ 57, so it is not above the negative control.** By the frozen rule it cannot be told apart from reconstruction disagreement.
- **Other clusters:** several `disappeared_since_walk1` clusters below the control (45, 22, 9 voxels) are unexplained.

## Ordo supermarket walks (joint SfM, scale unknown)

Two adapter fixes were needed before change ran on `ordo sfm` output: poses are read from the ledger's reference view, using its fisheye focal length and centre as a pinhole, and up and floor come from the ledger's declared +Z-up frame instead of the cloud. The sparse mono cloud had given an up vector 38° off vertical. Object-level change also needed the reader to accept `ordo objects` inventories (`min_m`/`max_m` boxes, `image` evidence, frame IDs inside evidence). Object-level change had not run on real inventories before this.

**Rule change, made after seeing these results.** Under `--common-frame`, fitness is now reported but not gated; only the held-out residual gates. Fitness measures how much two clouds overlap, and between a 168 k-point sparse mono cloud and a dense stereo cloud it was 0.06. That blocked every object decision, although the frame is shared by construction: all 2,173 images are in one model at 1.17 px.

Results (nominal metres, 1.4 m camera-height prior):

- **Cloud diff:** not usable. Most voxels "appear" wherever only the denser cloud reached; mono vs global shutter's largest cluster spans 18 m. The two dense stereo walks still give 37 clusters above the control. None is reported as a change.
- **Objects** (inventories of 84 mono, 50 global-shutter and 41 rolling-shutter instances): mono vs GS 19 moved, 3 added, 58 inconclusive, 35 not observed; mono vs RS 21 moved, 59 inconclusive, 24 not observed; GS vs RS 15 moved, 53 inconclusive, 8 not observed. Nothing is `unchanged`. Every `moved` result is a shelf section, displaced 18 cm to 1.9 m nominal. A "shelf section" box is an arbitrary slice of continuous shelving, so each walk slices it differently; these are detection artefacts, not moves.
- **No ground truth.** The videos carry no recording time, and I don't know whether anything in the store changed between walks.

## T3: supermarket rerun with structural anchors

The default anchors are `shelf section`, `shelf`, `fridge/freezer`, and `fridge`. `--structural-classes` replaces the entire list (comma-separated, case-insensitive, whitespace ignored around labels; `''` disables anchors). Both matched and unmatched anchors stay out of `objects` and its summary. Anchor matches use the unchanged same-class assignment and 2 m radius; the report pools their aligned centroid displacements across structural classes. `objects_noise` records count, median, and linearly interpolated p90 (null for no matches), in cm and map units for lengths. These are repeatability statistics, not known correspondences or a calibration of metric accuracy.

With at least five anchor matches and passing registration, the move threshold is the larger of the baseline and 3 × p90, labelled `measured`. Otherwise the baseline stays in place and the report says why. Failed registration still blocks movable decisions; any anchor statistics under a failed gate are diagnostic only. The visibility, geometry, and matching rules were kept fixed. These decisions were made before the reruns below; no thresholds or class choices were tuned to the results.

Run from the assigned worktree (use Bash):

```bash
root=/home/deepjyoti/Documents/Assigment/Ordo-assignment/.orchestration
out="$root/score-gaps/change-anchors/run-o7e4rnpu-a4"
for pair in 'mono stereo_gs' 'mono stereo_rs' 'stereo_gs stereo_rs'; do
  read -r w1 w2 <<< "$pair"
  time uv run --locked python -m ordo change \
    --walk1 "$root/ordo-run/$w1" --objects1 "$root/objects-$w1" \
    --walk2 "$root/ordo-run/$w2" --objects2 "$root/objects-$w2" \
    --common-frame --scale-unknown --output "$out/$w1-$w2"
done
time uv run --locked python -m ordo change \
  --walk1 "$root/bonn-run/before/map" --walk2 "$root/bonn-run/after/map" \
  --common-frame --capture1 "$root/bonn-run/before/converted" \
  --capture2 "$root/bonn-run/after/converted" --output "$out/bonn"
```

All four commands exited 0. Full JSON and Markdown reports are under `$out`; `runs.log` has the terminal timings. Supermarket lengths below are **nominal cm** (1.4 m camera-height prior):

| Walk 1 → walk 2 | Wall time | Registration (max held-out RMS) | Anchor matches | Median | P90 | Measured threshold | Movable decisions |
|---|---:|---|---:|---:|---:|---:|---|
| mono → stereo_gs | 73.725 s | pass (4.20 cm) | 19 | 103.93 | 177.62 | 532.87 | 3 not observed, 3 inconclusive |
| mono → stereo_rs | 44.656 s | pass (4.28 cm) | 21 | 97.26 | 179.19 | 537.57 | 4 not observed, 3 inconclusive |
| stereo_gs → stereo_rs | 75.472 s | pass (3.38 cm) | 15 | 87.56 | 188.03 | 564.08 | 3 inconclusive |

**What was verified:** None of the pairs reports a moved, added, or missing object. The 55 earlier shelf move calls no longer appear. The remaining movable instances were all unmatched; the measured thresholds are also above the unchanged 2 m matching radius, so even a matched movable could not be called moved at these noise levels. Bonn (22.088 s, no inventories) passed registration and had identical `registration`, `geometry_changes`, `objects`, and `summary` to the saved `bonn-run/change-v4` JSON. The person cluster remains transient and the 54-voxel box cluster is still below the 57-voxel negative control.

**What was not verified:** No ground truth establishes that the supermarket was unchanged. This rerun suppresses false shelf moves but cannot establish real movable-object recall or distinguish movement from inventory non-repeatability. The SfM scale and the geometry diff are not validated by the object rerun; the geometry algorithm was not changed.

A CLI override smoke check on the Bonn maps (no inventories or capture depth for this check) took 16.392 s and exited 0. The output JSON listed exactly `["cart", "shelf"]` under `objects_noise.structural_classes`:

```bash
time uv run --locked python -m ordo change \
  --walk1 "$root/bonn-run/before/map" --walk2 "$root/bonn-run/after/map" \
  --common-frame --structural-classes ' Shelf , CART ' --output "$out/cli-override"
```

Generated walk outputs exercised `detect_changes`: 5 jittered anchors yield a 78 cm threshold, a 100 cm basket move survives, a 50 cm cart displacement does not, and 4 anchors fall back to 15 cm. The tests also check that a custom class list replaces the defaults. Acceptance checks passed:

| Command | Wall time |
|---|---:|
| `uv run --locked ruff check` | 0.062 s |
| `uv run --locked ruff format --check` | 0.053 s |
| `uv run --locked pyright` | 28.587 s |
| `uv run --locked python -m unittest discover -s tests` | 83.856 s (184 tests) |

