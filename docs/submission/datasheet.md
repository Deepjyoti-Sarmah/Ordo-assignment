# Datasheet: worn-camera spatial scenes

## Contents

One **scene** is one walk through one space. It is the files written by `ordo map` and `ordo objects` for that walk:

| File | What it holds |
|---|---|
| `ledger.json` | One record per source frame:<ul><li>frame ID and timestamp</li><li>4×4 camera-to-world pose</li><li>intrinsics for the RGB and depth images</li><li>depth and confidence file names</li><li>the RGB video sample and its timestamp</li><li>whether the frame was fused</li></ul>Every missing pose, depth or RGB frame carries a stated reason, and the axis and world conventions are given at the top. |
| `cloud.ply` | Fused coloured points (binary little-endian XYZ RGB), in the world frame and units the ledger declares. |
| `scene.json` | The manifest that the viewer and `dataset/scene.py` read: title, up axis, camera path and units. It validates against `dataset/schema/scene-v1.schema.json`. |
| `inventory.json` | Object instances. Each has:<ul><li>label, position, box and view count</li><li>a confidence and a localisation spread</li><li>per-frame evidence: frame ID, timestamp, pixel box and the SHA-256 of the image</li></ul>The file also records the detector name, weights hash and settings, the thresholds, instances dropped for weak support, and suspected duplicates. |
| `frames/`, `crops/` | Blurred evidence JPEGs referenced by the inventory. |
| `report.json`, `topdown.png`, `trajectory.csv` | Floor fit, coverage, timings, the plan view and the camera path. |
| `change_report.json` (per pair of walks) | Registration residuals, frozen thresholds and each change cluster with its kind, size, location and transient flag. |

`python dataset/verify.py <scene.json>` checks a manifest against the schema and the loader's rules. The loader (`dataset/scene.py`) reads only the manifest: title, up axis, camera positions and objects. Per-frame poses, intrinsics, timestamps and depth paths are in `ledger.json`, which has no loader yet. Points are in `cloud.ply`, which is plain PLY. There is no single export command yet. A scene is the set of files above, written into one folder.

## Sources

| Scene | Pose source | Depth | Units |
|---|---|---|---|
| Stray Scanner sample `8653a2142b` | ARKit VIO | iPhone LiDAR, 256×192 | metres |
| Bonn RGB-D, static and box walks | mocap ground truth | structured light, 640×480 | metres |
| LaMAR HoloLens 2 sessions | device VIO | ToF | metres |
| Ordo supermarket, three walks | COLMAP SfM, joint over all walks | none (SfM points) | SfM units until the stereo baseline is known |

Public data keeps its own licence: LaMAR is CC BY-SA 4.0; check Bonn's terms on its page before redistributing. Ordo's footage is private and is not in this repository.

## Method

Each depth frame is paired with a raw RGB video sample by frame ID, and a per-capture image test checks the pairing. `ordo map` colours the cloud only when that test passes. `ordo objects` records the test's status but still runs if it fails, so check `inventory.pairing.status` before using its results. Depth is back-projected through recorded poses with no pose refinement, then fused into voxels kept only if seen from at least two views. The floor is fitted by RANSAC rather than taken from an assumed axis.

Objects come from YOLO detections:
- the sample uses COCO classes
- the supermarket uses a store-specific prompt-free YOLOE model

Detections are located in 3D through depth, or through the SfM cloud with a fisheye projection. They merge across frames when they share a class and lie close together. Two detections in the same frame are never merged.

## Known errors

- **Scale:** on Bonn the fused map is about 3% small against the laser scan: 14.4 cm short over 5.29 m. The cause is not isolated.
- **Surface error against the laser:** 1.68 cm median and 5.66 cm p90 on the box walk; 3.08 / 11.54 cm on the static walk, which fails the gate set before the run.
- **Labels:** COCO labels are wrong for some store and office objects. One example: a tall cabinet was labelled "refrigerator".
- **Duplicates:** the merge rule can leave duplicates of the same object. Instances within twice the merge distance are listed in `suspected_duplicates` rather than silently merged.
- **Change:**
  - On Bonn, the placed box is found in the right place but is below the noise level measured on a walk compared with itself, so it is not reported.
  - The transient rule also marked 2 clusters transient on a walk where nothing moved.
- **Ordo scenes:** no metric scale, no IMU, and no reference measurement, so no accuracy figure exists for them.

## Privacy

Raw recordings never enter Git, issues, logs or CI. Before any evidence image is encoded, every person found by either of two detectors is blurred in memory: the primary model, plus a COCO person model. A person missed by both detectors would stay unblurred. `ordo objects` also colours `context.ply` from the blurred frames. `ordo map --blur-people` re-decodes each fused frame at full resolution, detects people with the COCO model, and blurs them before they colour `cloud.ply`. Geometry is unchanged: on Bonn's box walk all 1,302,278 points sat in identical positions with and without it. The detector found the person in frames 240 and 320 (about 42% of each frame) and nothing in frames 0 and 640. Without the flag, `cloud.ply` keeps raw colours. The Bonn clouds are uncoloured anyway, because their pairing check is `assumed`. Faces are covered by the person blur; there is no separate face detector. No blurred output has had independent human review.
