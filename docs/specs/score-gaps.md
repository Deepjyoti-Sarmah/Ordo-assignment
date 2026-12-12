# Spec: close the graded gaps before submission

Base: `integration/first-reconstruction`. Grading rule from the brief: honest numbers beat pretty clouds. A ticket that cannot meet its target reports what blocked it, with numbers. It never relaxes a gate silently or invents a value.

Shared rules for every ticket:
- Raw media and derived outputs stay out of Git. Write run outputs under the absolute path `/home/deepjyoti/Documents/Assigment/Ordo-assignment/.orchestration/score-gaps/<ticket-id>/`.
- Never send data or media to an external service.
- Tests use generated fixtures only and download nothing. Add new test files to the `[tool.ruff] include` and `[tool.pyright] include` lists in `pyproject.toml`.
- Python 3.13, `uv run --locked`, strict pyright, ruff, ruff format. Follow `CODING_STANDARDS.md`.
- Record in the doc you write: the exact command, its runtime, what was verified, and what was not.
- Fix the method (feature selection, thresholds) before computing the map-side numbers. If you change it after seeing a result, say so in the doc.

Absolute data paths (all local, read-only):
- Bonn maps in the shared mocap/laser frame (metres): `.orchestration/bonn-run/before/map/` (static_close_far) and `.orchestration/bonn-run/after/map/` (placing_nonobstructing_box), each with `cloud.ply`, `ledger.json`, `trajectory.csv`.
- Bonn converted captures: `.orchestration/bonn-run/{before,after}/converted/` (`rgb.mp4`, `depth/`, `odometry.csv` = mocap poses, `camera_matrix.csv`, `provenance.json`).
- Bonn raw sequences: `data/external/bonn-rgbd/extract-static_close_far/` and `data/external/bonn-rgbd/rgbd_bonn_placing_nonobstructing_box/` (TUM layout: `rgb/`, `depth/`, `groundtruth.txt`).
- Bonn laser: `data/external/bonn-rgbd/derived/laser_xyz_f32.npy`, `data/external/bonn-rgbd/rgbd_bonn_groundtruth_1mm_section.ply`. Existing protocol and tools: `docs/validation/bonn-run.md`, `scripts/benchmark/bonn_laser_compare.py`, `scripts/benchmark/bonn_corner_boxes.json`.
- Ordo supermarket (joint SfM, SfM units, +Z up, floor z = 0): `.orchestration/ordo-run/{mono,stereo_gs,stereo_rs,joint}/`.
- Supermarket inventories: `.orchestration/objects-{mono,stereo_gs,stereo_rs}/inventory.json`.

Paths starting `.orchestration/` or `data/` are relative to `/home/deepjyoti/Documents/Assigment/Ordo-assignment/` (the main checkout, not your worktree).

## T1 `bonn-distances` (Part C: at least 3 distances, one over 5 m)

The brief wants at least three map-vs-reference distances, one over 5 m, with errors in cm. We have one: room corners A (before map) to B (after map), 5.291 m laser vs 5.147 m map. No single map contains two corners.

Build `scripts/benchmark/bonn_distances.py` that measures distances between features identifiable in both the laser and the Bonn maps. Both maps share the laser frame, so cross-map distances are allowed when labelled. Candidates: separations between parallel planes (wall to wall, floor to ceiling, floor to a table or cabinet top), plane-to-corner distances, and corner-to-corner. Fit planes robustly (RANSAC plus least-squares refit) inside axis-aligned boxes frozen in a committed JSON (`scripts/benchmark/bonn_distance_features.json`) before the map-side values are computed. Report each distance's laser value, map value, signed error in cm and relative error, plus each feature's plane RMS and inlier count.

Acceptance: at least 3 distances, at least one over 5 m, written to `docs/validation/bonn-distances.md` with the run command and output path. Unit tests on generated planes and boxes recover known separations within 1 mm. If fewer than 3 features are resolvable in both, the doc says exactly which and why.

## T2 `bonn-drift` (Part C: loop-closure drift with ground truth)

We have no drift number with ground truth. Bonn has mocap poses for every frame. Build `scripts/benchmark/bonn_drift.py`. It estimates the camera trajectory from Bonn RGB-D alone, without mocap: frame-to-frame RGB-D odometry with OpenCV (ORB features, depth back-projection, PnP RANSAC), or pycolmap if simpler. Then compare against mocap.

Report for each sequence:
- ATE RMSE after a single SE(3) alignment that uses only the first 2 s of frames;
- end-point drift in cm, and as a % of path length;
- relative pose error per metre;
- where the sequence returns near its start (mocap positions within 0.3 m), the start-vs-end gap of the estimate against the true gap.

Explain what the drift is and what would fix it (loop closure, IMU, global BA), using the numbers.

Acceptance: `docs/validation/drift.md` with numbers for at least `static_close_far`, the command, and runtime. Unit tests on a synthetic rendered or synthetic-point trajectory recover a known drift. If odometry fails on part of a sequence, report the failed frame ranges; never interpolate.

## T3 `change-anchors` (Part F: a usable supermarket change result)

On the supermarket walks, object change calls every matched "shelf section" moved by 18 cm to 1.9 m. Each walk slices continuous shelving differently, so this is localisation noise, not change. In `ordo/change.py`, add structural classes: by default `shelf section`, `shelf`, `fridge/freezer` and `fridge`, overridable with a CLI flag `--structural-classes`. They never get `moved`, `added` or `missing`. Instead, their matched displacements give a measured localisation noise (count, median, p90) reported under `objects_noise`.

Movable classes are judged with the threshold max(existing threshold, 3 × the structural p90 displacement), labelled as measured. Without at least 5 structural matches, keep the current behaviour and say so in the report.

Acceptance: synthetic tests where jittered shelves stay out of the change list and a basket moved beyond the noise is `moved`; the Bonn and existing tests still pass. Rerun the three supermarket object-change pairs:

`--walk1/--walk2 .orchestration/ordo-run/<w>`, `--objects1/--objects2 .orchestration/objects-<w>`, `--common-frame --scale-unknown`

Write the outputs under `.orchestration/score-gaps/change-anchors/` and record the summaries in a new section of `docs/validation/change.md`.

## T4 `object-instances` (Part E: one physical object = one instance; at least 5 work-relevant classes)

Supermarket inventories are dominated by "shelf section" boxes that slice shelving arbitrarily, and products and signage are missing. In `ordo/inventory.py` (and `ordo/vocabulary.py` for the store vocabulary):

1. Merge same-class structural instances whose 3D boxes overlap or abut (gap at most 0.25 m nominal at the map's scale, aligned along the shelf's long axis) into one shelving-run instance, keeping the union of evidence.
2. Make the store vocabulary map detector labels to work-relevant classes, including product groups, signage, price labels, doors and exits, carts and baskets, fridges, and fire extinguishers. Keep the person always-blurred rule.
3. Add a duplicate audit to the inventory report: same-class pairs closer than the merge distance after deduplication (should be 0) and the class histogram.

Acceptance: unit tests for merging and the audit on synthetic boxes; existing objects tests pass. Do not run the detector on real video (CPU heavy; the orchestrator reruns it). Document the rule in `docs/objects.md`.

## T5 `dataset-sfm` (Part G: loadable dataset for the supermarket walks)

The dataset schema and loader in `dataset/` were built for metric captures. Make `dataset/` load `ordo sfm` walk outputs (`scene.json` with `path_sfm` and units "SfM units (scale unknown)", `ledger.json` with per-view fisheye intrinsics and poses, `cloud.ply`, `trajectory.csv` with `x_sfm`) and the supermarket inventories. Do it without pretending the units are metres: units travel as a field. Add a test with a generated miniature sfm walk.

Acceptance: `dataset/verify.py` passes on all four `.orchestration/ordo-run/` walk folders and the three inventories (record the command and output in `dataset/README.md` or a new section of the existing dataset doc); `uv run --locked python -m unittest discover -s dataset -p 'test_*.py'` passes. Edit only `dataset/` and its docs.
