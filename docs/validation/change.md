# Walk-to-walk change detection (Part F)

```sh
uv run python -m ordo change --walk1 MAP1 --walk2 MAP2 --output OUT \
    [--objects1 OBJ1 --objects2 OBJ2]
```

`MAP*` are `ordo map` output dirs. `OBJ*` are `ordo objects` output dirs; leave both out to get geometry-level changes only. `OUT` receives `change_report.json` and `change_report.md`. Only `ordo/walk_outputs.py` reads these formats, and its assumptions are copied into every report.

## Method

1. **Up axis.** For each walk, the up axis is fitted from the dominant surface-normal axis along which the camera path varies least. If that axis lies within 30° of ±Y, it gets the sign with +Y positive, because ARKit and ARCore both define +Y as up. Otherwise the sign points from the cloud toward the cameras.
2. **Registration.** Both clouds are levelled. The yaw search uses 2° steps, refined to 0.5°, and scores each yaw by FFT correlation of top-down height-span images; a vertical histogram gives the height offset. Point-to-plane ICP then runs on 5 cm voxels with correspondence gates of 40/20/10/5 cm. The report gives fitness (share of points within 5 cm), inlier RMSE, and the walk2→walk1 4×4 transform.
3. **Held-out validation.** A 2-fold, 1 m checkerboard in XZ: each fold refits on one parity of both clouds, starting from the coarse estimate, and scores point-to-plane residuals on the other parity. Registration uncertainty = max held-out RMS + max disagreement between the fold and full transforms over the overlap box. This is a conservative figure, not a calibrated sigma.
4. **Objects.** Walk-2 instances are moved into walk 1's frame and matched to walk-1 instances by Hungarian assignment within each class, gated at 2 m. A matched pair is `moved` when its displacement exceeds max(3 × uncertainty, 15 cm), and `unchanged` otherwise. An unmatched instance becomes `missing` (or `added`) only when the other walk saw through its location in at least 3 sampled frames, judged from depth buffers rendered from that walk's cloud and poses. If the other walk saw a surface there, the result is `inconclusive` (a likely detection miss). If it saw neither, the result is `not_observed`. When the registration gate fails (fitness < 0.30 or held-out RMS > 5 cm), every object decision is `inconclusive`.
5. **Geometry.** Voxels are 10 cm. A voxel counts as changed when it is occupied in one aligned walk, has no point of the other walk within 1.5 voxels, and the other walk saw through it in at least 3 frames. Changed voxels are grouped into 26-connected clusters of at least 8 voxels. The depth proxy is built from each walk's own fused cloud, so a surface that one walk failed to fuse counts as seen-through space. That is the main source of false clusters.

All thresholds sit in `ordo.change.ChangeThresholds`, were set before any real revisit was evaluated, and are copied into each report. They are engineering defaults, not calibrated values.

## Verification

- `tests/test_change.py` builds a ray-cast synthetic room. Walk 2's world is Z-up, yawed 37° and shifted. The test asserts recovery of the transform (< 0.5°, < 3 cm), one `moved` box (80 cm), one `missing` bin in a region walk 2 observed, one `added` cart, one `not_observed` chair in a region walk 2 never viewed, and the unchanged static objects. It also checks the geometry cluster at the removed bin and the adapter formats.
- `scripts/change_selftest.py CAPTURE WORK` is a **registration self-test, not a change result**. It splits one capture into overlapping frame ranges, moves the second range's world by a known yaw and translation, runs `ordo map` on both ranges, then runs `ordo change`. On the public Stray Scanner sample `8653a2142b` (frames 0–259 vs 150–411, 73° yaw, (0.8, −0.3, 1.5) m), the recovered transform was off by 0.36° and 0.8 cm, with fitness 0.73, inlier RMSE 2.2 cm, held-out RMS 1.86/1.86 cm, and uncertainty 2.8 cm. On this static negative control the geometry diff still produced 7 clusters of 9–44 voxels. That is reconstruction disagreement between the two ranges, not change, so `negative_control_max_voxels = 44` was frozen from it before any real revisit was evaluated. Each cluster reports `above_negative_control`. The pieces of one capture share drift and sensor state, so this overstates the accuracy to expect across two real walks.

Not verified: real two-walk accuracy, the visibility proxy on real occlusion, and the detection-dependent object statuses on real inventories.
