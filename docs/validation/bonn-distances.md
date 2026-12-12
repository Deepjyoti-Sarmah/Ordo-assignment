# Bonn map-vs-laser distances (Part C)

This page measures distances between planar features of the Bonn room. Each distance is computed twice: once in the publisher's Leica BLK360 laser section (method `laser_scan`, **not a tape measurement**) and once in the `ordo map` clouds of the two Bonn walks. Both maps are already in the laser frame through the publisher's pose chain, so nothing is registered. A distance may pair a feature in the "before" map (`static_close_far`) with one in the "after" map (`placing_nonobstructing_box`); such rows are labelled **cross-map**. Map building and the cloud gates are in [bonn-run.md](bonn-run.md).

## Order of the freeze

1. `cde2049` commits `scripts/benchmark/bonn_distance_features.json`: plane boxes, corner definitions, distance pairs with their anchor points, and every fit and support threshold. The boxes come from axis histograms and density grids of the laser section alone, subsampled 1 in 50. Map clouds were looked at only as coverage grids (where each map has points), never for plane positions or residuals.
2. `0ce0304` adds the tool and its generated-fixture tests.
3. This page is the first commit with map-side numbers. Nothing in the JSON or the tool changed after the map-side run.

The box half-thickness (±0.10 m along the normal) was chosen with the published ~7 cm wall offsets from bonn-run.md in mind, so that a map wall displaced by that much is not cut by its box. That is map knowledge, and it entered before the freeze.

## Method (`scripts/benchmark/bonn_distances.py`)

- **Laser input.** `laser_xyz_f32.npy` is memory-mapped and read in 4 M-row chunks. Every 5th point is kept (about 10.9 M of 54.7 M). Map input is the full `cloud.ply` (x y z).
- **Plane fit.** For each box, in the laser and in each map separately: 500 RANSAC hypotheses (seed 0) are scored on at most 200,000 points with a 2 cm inlier band. Then come two least-squares (SVD) refits on all box points within 2 cm of the plane. The reported RMS and inlier count use those final inliers.
- **Support gate (frozen).** A feature is `poorly_supported` if it has fewer than 500 inliers, an inlier fraction below 0.25, or a map normal more than 10° from the laser normal. Any distance that uses it is `blocked`, with the reason, and gets no map value. A plane pair more than 10° from parallel, or a corner whose normal matrix has a condition number above 10, also blocks.
- **Plane separation.** Both planes are intersected with the line through the frozen anchor point, running along the pair's mean normal. The distance is the gap between the two intersections. Laser and map use the same anchor, so a tilted map plane is measured at the same place as the laser one.
- **Corner.** A corner is the intersection of three fitted planes. A corner–corner distance is the Euclidean distance between the two corners.
- **Error.** Signed error = map − laser, in cm. Relative error = signed error / laser distance.

## Command and runtime

```sh
uv run --locked python scripts/benchmark/bonn_distances.py \
  --laser-xyz /home/deepjyoti/Documents/Assigment/Ordo-assignment/data/external/bonn-rgbd/derived/laser_xyz_f32.npy \
  --before-map /home/deepjyoti/Documents/Assigment/Ordo-assignment/.orchestration/bonn-run/before/map/cloud.ply \
  --after-map /home/deepjyoti/Documents/Assigment/Ordo-assignment/.orchestration/bonn-run/after/map/cloud.ply \
  --features scripts/benchmark/bonn_distance_features.json \
  --output /home/deepjyoti/Documents/Assigment/Ordo-assignment/.orchestration/score-gaps/bonn-distances/distances.json
```

The run took 40 s wall clock with a peak RSS of 0.99 GB (`/usr/bin/time -v`) on an i5-12450H, CPU only. The output is git-ignored.

## Results (2026-12-13)

| ID | Feature pair | Map(s) | Laser (m) | Map (m) | Error (cm) | Relative | Flag |
|---|---|---|---|---|---|---|---|
| D1 | left wall ↔ right wall (room width) | before + after, **cross-map** | 5.2925 | 5.2714 | −2.11 | −0.40% | |
| D2 | corner A (floor/left/back) ↔ corner B (floor/right/back) | before + after, **cross-map** | 5.2904 | 5.2146 | −7.58 | −1.43% | corner A is fit-sensitive (see R1) |
| D3 | floor ↔ left desk top | before | 0.7312 | 0.7524 | +2.11 | +2.89% | laser feature ambiguous |
| D4 | floor ↔ right desk top | after | 0.7447 | 0.7367 | −0.80 | −1.08% | |
| D5 | floor ↔ left desk top | after | 0.7312 | 0.8157 | +8.45 | +11.55% | laser feature ambiguous |
| D6 | back wall ↔ cabinet front | after | — | — | blocked | — | after-map cabinet front has 11 points in its box (< 500), and its normal is 12.5° from the laser's |
| D7 | cabinet side ↔ right wall | after | 0.5167 | 0.4857 | −3.11 | −6.02% | |
| D8 | left wall ↔ cabinet side | before + after, **cross-map** | 4.7745 | 4.7379 | −3.67 | −0.77% | |
| R1 | corner A ↔ corner B, using the 4e947c4 corner boxes | before + after, **cross-map** | 5.2904 | 5.2094 | −8.10 | −1.53% | reproduction check |

Seven distances resolve, and D6 is blocked by the frozen gate. Two distances exceed 5 m: D1 and D2. Both are cross-map, because no single map spans the room; see bonn-run.md. With D3 and D5 set aside (below), five distances remain clean: D1, D2, D4, D7 and D8. The ones measured within a single map are D4 and D7.

**Post-hoc flag, not a frozen gate.** In the laser, `desk_left_top` fits with an 11.0 mm RMS and is tilted 2.4°. Every other laser plane fits at 2.2–5.7 mm. Read after the run, the laser histogram in that box shows two surfaces of similar area: the desk at y = 0.72 m and something about 7 cm above it (y = 0.79 m). The fit straddles both. The after map's left desk is at y ≈ 0.81 m, so D5 most likely pairs the map's upper surface with the laser's mixed plane. That would explain its +8.4 cm, against +2.1 cm for the same laser feature in the before map (D3). The frozen gate had no laser-RMS limit, so the tool still reports D3 and D5 as `ok`. They are flagged here rather than removed. A laser-RMS gate (for example, ≤ 6 mm) would have rejected `desk_left_top`, but it was not part of the freeze.

### Reproducing the published A–B value

The published pair is 5.291 m laser and 5.147 m map, an error of −14.4 cm. The laser side reproduces (5.2904 m). The map side does not reproduce with RANSAC: on the identical 4e947c4 boxes, RANSAC gives 5.2094 m (R1). An ad-hoc check with the old trimmed-least-squares `fit_plane` from `bonn_laser_compare.py` on the same box points gave 5.1474 m, which matches the published value. That check is not committed, and the script was not kept. The difference is almost all in corner A's x: −2.718 m with the old fit and −2.781 m with RANSAC. The before map's left wall is a thick, partly doubled surface:

- for z < −3.2 it peaks at about x = −2.74, against −2.78 in the laser;
- it has a recess mapped at x ≈ −2.84 (laser −2.94) for −3.2 < z < −2.4;
- it peaks at about −2.68 nearer the camera.

A mean-type fit and a 4 cm-slab RANSAC therefore pick different walls. **Corner A in the before map is uncertain by about 6 cm, depending on the fit method.** This uncertainty matters more than any one error value in D2 or R1.

### Feature fit quality

RMS is in mm, over the final inliers. "Inliers / box" is the inlier count over the number of box points. Angle is between the map normal and the laser normal.

| Plane | Laser RMS, inliers / box | Before map RMS, inliers / box, angle | After map RMS, inliers / box, angle |
|---|---|---|---|
| floor | 2.2, 852,720 / 860,296 | 11.4, 171,141 / 326,011 (0.52), 3.1° | 11.3, 129,104 / 191,878 (0.67), 0.4° |
| left_wall | 3.1, 372,687 / 416,871 | 11.2, 30,291 / 76,510 (0.40), 1.9° | not used |
| right_wall | 4.4, 417,351 / 479,577 | not used | 11.0, 5,779 / 8,996 (0.64), 4.7° |
| back_wall | 4.6, 1,119,716 / 1,120,936 | 11.5, 6,243 / 16,277 (0.38), 4.1° | 11.3, 26,709 / 73,794 (0.36), 1.2° |
| desk_left_top | **11.0**, 93,847 / 150,153 | 11.0, 7,392 / 11,443 (0.65), 1.5° | 9.9, 9,103 / 11,338 (0.80), 3.0° |
| desk_right_top | 5.7, 82,056 / 106,344 | not used | 11.7, 20,338 / 29,083 (0.70), 1.2° |
| cabinet_side | 5.7, 258,265 / 258,665 | not used | 11.4, 67,550 / 115,768 (0.58), 4.8° |
| cabinet_front | 3.5, 107,409 / 115,279 | not used | **poorly supported**: 11 / 11, 12.5° |
| legacy_floor | 2.2, 852,720 / 855,548 | 11.0, 136,654 / 200,204 (0.68), 1.1° | 11.2, 128,877 / 188,104 (0.69), 0.4° |
| legacy_left_wall | 3.1, 372,695 / 426,200 | 10.7, 28,323 / 57,933 (0.49), 1.3° | not used |
| legacy_right_wall | 4.4, 417,351 / 477,365 | not used | 10.8, 5,530 / 8,009 (0.69), 3.9° |
| legacy_back_wall | 4.6, 1,119,716 / 1,120,083 | 11.3, 5,991 / 11,123 (0.54), 1.5° | 11.2, 26,732 / 59,277 (0.45), 1.5° |

Every map RMS sits near 11 mm. That is the RMS of points spread evenly across the ±2 cm inlier band (0.02/√3 = 11.5 mm). The map surfaces are thicker than the band, so map RMS here reflects the threshold, not surface quality. The inlier fraction (0.36–0.80) and the normal angle are the informative columns. Map normals are 1–5° off the laser normals. The before map floor rises from y ≈ 0.02 m at x = −1 to 0.11 m at x = +1. That bend matches the before map's failed cloud gates in bonn-run.md.

## What was verified

- `uv run --locked python -m unittest tests.test_bonn_distances` passes 16 tests on generated fixtures:
  - A noisy plane with 33% clutter is recovered to within 1 mm in offset and 0.2° in normal.
  - Parallel-plane separation (5.25 m) is exact and does not depend on the anchor.
  - A plane tilted 2° is measured at the anchor.
  - The corner of three orthogonal planes is exact, and a degenerate corner reports an infinite condition number.
  - In a generated 5.3 m room with a desk, a map scaled by 0.99 gives width, desk height and corner–corner laser values within 1 mm and the expected −1% error.
  - A map plane with too few points, a non-parallel pair, and a map plane rotated 12.7° each block with the stated reason.
  - Malformed feature files are rejected, and the committed feature file parses.
  - The PLY reader, the laser stride and the CLI work end to end.
- The full suite (`uv run --locked python -m unittest discover -s tests`, 197 tests), `ruff check`, `ruff format --check` and strict `pyright` (0 errors) pass.
- The legacy trimmed-LS fit reproduces the published 5.147 m map A–B value on the 4e947c4 boxes. The script for this check is not committed.

## What was not verified

- This is not a tape measurement, and it says nothing about the user's walks or phone poses.
- No distance > 5 m lies within one map. D1 and D2 depend on both maps sharing the laser frame, so they mix each map's own pose and depth errors.
- The relative-error gate for distances over 5 m (1.5% in the protocol) was not applied as a pass/fail here. D1 (−0.40%) would pass it, and D2 (−1.43%) would pass narrowly. Given the corner A sensitivity above, D2's margin is not meaningful.
- Laser features were not checked against a second, independent laser fit. The laser was thinned 1 in 5 and not used at full density.
- Laser and map can see different surfaces inside the same box, for example where the map compresses the left-wall recess inward. Only per-feature RMS, inlier fraction and normal angle guard against this. The desk case shows that these guards can let a mismatch through.
- The boxes and anchors were not varied, so how sensitive the distances are to box placement is unmeasured, except for corner A, which moves about 6 cm with the fit method.
