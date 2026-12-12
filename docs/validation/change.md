# Walk-to-walk change detection (Part F)

```sh
uv run python -m ordo change --walk1 MAP1 --walk2 MAP2 --output OUT \
    [--objects1 OBJ1 --objects2 OBJ2] [--capture1 CAP1 --capture2 CAP2] \
    [--common-frame] [--scale-unknown]
```

Use `--common-frame` when the walks already share one frame (a joint COLMAP model, or Bonn's laser frame). The transform is kept at identity. ICP runs only as a diagnostic: its would-be update is reported as `rejected_icp_update_cm`, and `common_frame_suspicious` is set when that update exceeds the uncertainty. Both checkerboard parities score identity residuals with nothing fitted, and uncertainty is their max RMS. `--capture1/--capture2` point at the walks' capture dirs. Visibility then comes from each frame's real depth (min-pooled to 64 px wide) instead of the fused-cloud proxy, which also enables the transient split described below. Captures are metric, so they cannot be combined with `--scale-unknown`. Use `--scale-unknown` for SfM-unit maps. Both walks are then scaled by one **nominal** metres-per-unit factor chosen so walk 1's median camera height above the floor is 1.4 m (a chest-worn prior). With that factor the frozen metric thresholds still apply. Every `*_m`/`*_cm` field is then in nominal metres, and `*_map_units` fields (uncertainty, transform) are exact in map units. The report's `units` block labels which case applies.

**Transients.** Inventory instances of class person/people/pedestrian/human are left out of matching and listed under `transients`. A geometry cluster within a person's extent + 0.5 m, or one that is person-shaped (0.9–2.1 m tall along up, ≤ 1.0 m wide), gets a `transient` reason and does not count as a scene change.

`MAP*` are `ordo map` output dirs. `OBJ*` are `ordo objects` output dirs; leave both out to get geometry-level changes only. `OUT` receives `change_report.json` and `change_report.md`. Only `ordo/walk_outputs.py` reads these formats, and its assumptions are copied into every report.

## Method

1. **Up axis.** For each walk, the up axis is fitted from the dominant surface-normal axis along which the camera path varies least. If that axis lies within 30° of ±Y, it gets the sign with +Y positive, because ARKit and ARCore both define +Y as up. Otherwise the sign points from the cloud toward the cameras.
2. **Registration.** Both clouds are levelled. The yaw search uses 2° steps, refined to 0.5°, and scores each yaw by FFT correlation of top-down height-span images; a vertical histogram gives the height offset. Point-to-plane ICP then runs on 5 cm voxels with correspondence gates of 40/20/10/5 cm. The report gives fitness (share of points within 5 cm), inlier RMSE, and the walk2→walk1 4×4 transform.
3. **Held-out validation.** A 2-fold, 1 m checkerboard in XZ: each fold refits on one parity of both clouds, starting from the coarse estimate, and scores point-to-plane residuals on the other parity. Registration uncertainty = max held-out RMS + max disagreement between the fold and full transforms over the overlap box. This is a conservative figure, not a calibrated sigma.
4. **Objects.** Walk-2 instances are moved into walk 1's frame and matched to walk-1 instances by Hungarian assignment within each class, gated at 2 m. A matched pair is `moved` when its displacement exceeds max(3 × uncertainty, 15 cm), and `unchanged` otherwise. An unmatched instance becomes `missing` (or `added`) only when the other walk saw through its location in at least 3 sampled frames, judged from depth buffers rendered from that walk's cloud and poses. If the other walk saw a surface there, the result is `inconclusive` (a likely detection miss). If it saw neither, the result is `not_observed`. When the registration gate fails (fitness < 0.30 or held-out RMS > 5 cm), every object decision is `inconclusive`.
5. **Geometry.** Voxels are 10 cm. Points within 6 cm of each walk's own fitted floor are left out, so a floor object is not absorbed by the other walk's floor. A non-floor voxel counts as changed when no non-floor point of the other walk lies within 1.5 voxels, and the other walk either saw through it in at least 3 frames or, up to 0.5 m above the floor, saw bare floor directly beneath it (the footprint is dropped onto the other walk's floor). Changed voxels are grouped into 26-connected clusters of at least 8 voxels. With per-frame depth, a voxel whose last observed state in its own walk is free, such as a person who walked off, goes into a cluster labelled `transient`. The depth proxy is built from each walk's own fused cloud, so a surface that one walk failed to fuse counts as seen-through space. That is the main source of false clusters.

All thresholds sit in `ordo.change.ChangeThresholds` and are copied into each report. They are engineering defaults, not calibrated values. All but `negative_control_max_voxels` were set before any real revisit was evaluated. That one was re-frozen after the method changed, and the method changed after the first Bonn result had been seen (see below), so Bonn is not a blind test of the current method.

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

- **Registration** under the common frame: held-out RMS 3.6/3.3 cm, uncertainty 3.6 cm. The gate fails on fitness (0.24 < 0.30) because the walks overlap only partly. ICP wanted a 61 cm update; it was rejected and flagged suspicious.
- **Person:** the 198-voxel `appeared_in_walk2` cluster at y 0.27–1.24 m (x 0.05..0.83, z −3.72..−2.39) is labelled transient, since its last state in walk 2 is free.
- **Box:** a non-transient `appeared_in_walk2` cluster of 54 voxels, centroid (0.09, 0.26, −3.36), AABB x −0.14..0.27, y 0.07..0.31, z −3.71..−2.99. That is about 0.41 × 0.72 × 0.24 m on a floor at y≈−0.06. Back-projecting after-walk depth at the box in frames 648, 680 and 715 gives a top surface at y≈0.27 and a front face at z≈−3.01, x≈0.0–0.03, inside the cluster box. **The box is localised, but 54 ≤ 57, so it is not above the negative control.** By the frozen rule it cannot be told apart from reconstruction disagreement.
- **Other clusters:** several `disappeared_since_walk1` clusters below the control (45, 22, 9 voxels) are unexplained.
