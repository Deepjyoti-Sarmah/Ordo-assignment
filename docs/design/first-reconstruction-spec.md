# Spec: Verify multi-view geometry on one sample capture

## Problem Statement

Before building colour fusion or object mapping, we need evidence that depth observations from different views land in a common coordinate frame in metres. A plausible-looking point cloud does not catch all unit, calibration, pose-direction, or frame-pairing errors.

## Solution

One local command reconstructs a small uncoloured PLY and writes a JSON alignment report for the pinned Stray Scanner sample. The report separates successful processing from passing geometric evidence. It does not claim absolute scale accuracy or validation on the final phone footage.

## User Stories

1. As a developer, I want a reproducible sample source and command so that I can reproduce both artifacts in a fresh checkout.
2. As a developer, I want each depth image paired with its camera pose by source frame ID so that ordering assumptions cannot silently move geometry.
3. As a downstream caller, I want validated depth observations in metres with the calibration and pose needed to project them, without knowing the capture file layout.
4. As a developer, I want a malformed required record to name the frame, file, and issue so that I can correct the capture or recipe instead of chasing a partial reconstruction.
5. As a reviewer, I want independent expected coordinates for a synthetic case so that I can detect unit errors, camera-axis errors, and reversed transforms.
6. As a reviewer, I want distances to a reference wall, measured on other views that were not used to fit the wall, so that refitting cannot hide pose errors.
7. As a reviewer, I want a shared static feature check so that sliding along a wall is not mistaken for alignment.
8. As a reviewer, I want frame IDs, measurement counts, omissions, thresholds, and a verdict in the report so that the result can be checked without an agent's summary.
9. As a repository maintainer, I want media-free CI and local-only real sample artifacts so that public Git history contains no capture media.

## Implementation Decisions

- **One vertical slice, no ticket blockers.** Read the old shared-intrinsics export, project selected frames into the native capture world, then verify and export. Use Python 3.13 via `uv` with locked dependencies. Keep the existing bootstrap checks, and add formatting, linting, and strict typing for new pipeline code; do not retrofit the agent runner.
- **Capture seam:** Join the 16-bit depth PNGs and odometry records by source ID. Preserve frame IDs. Validate required calibration, poses, and depth inputs; diagnose missing, duplicate, or malformed required records. Treat zero depth as unusable, omit it, and count omissions. The capture adapter converts millimetres to metres and owns explicit conversion from the calibration image domain to the depth raster. Document the source calibration and axis conventions; don't infer the reference image size from the principal point. No RGB decoding or pairing is needed.
- **Projection seam:** A public projection operation accepts a validated depth observation and returns world points in metres using the recorded camera-to-world pose. Specify the input depth interpretation, camera axes, direction of transforms, and invalid-depth handling. Do not estimate or refine poses, rescale the world to fit the wall, or realign individual views.
- **Command seam:** `python -m ordo reconstruct --capture <directory> --output <directory>` produces `cloud.ply` (finite, uncoloured XYZ in metres) and `report.json`. A complete diagnostic report may say `pass`, `fail`, or `inconclusive` in its top-level `status`; a nonzero command exit signals an input/execution error. A complete `fail` or `inconclusive` report is useful, but does not complete the geometry milestone.
- **Sample recipe:** Use a repeatable sample-specific recipe with fixed IDs, selection windows or coordinates, and a selection rationale. Select by visibility and static scene structure, not by minimizing final residuals. Use at least one reference and two other views of the same fixed wall and shared identifiable static feature, with at least one evaluated camera centre ≥0.10 m from the reference. If the scene does not support the required evidence, report why it is inconclusive rather than inventing windows, fit quality, or correspondences.
- **Diagnostic measurements:** Fit a plane to a wall patch in the reference view only. Report per-view valid counts, median and p90 absolute distance of the held-out wall points to that plane, and separation of the observed world positions of the shared feature. Report distances in centimetres and publish the method, IDs, and thresholds. For this first diagnostic, require p90 ≤5 cm in each held-out wall patch and maximum pairwise feature separation ≤10 cm. These are gross-misalignment checks, not asserted sensor accuracy. If the sample cannot meet them, preserve the result and escalate; do not loosen the gates to pass.
- **Reproduction and privacy:** Document the sample revision, archive checksum, dependency setup, command, and report interpretation. Keep the sample and generated PLY/unredacted media out of Git, public issue attachments, and CI artifacts. Only use tiny generated fixtures in CI.

## Testing Decisions

- **Public projection:** Use literal, independently calculated expected world coordinates with nontrivial rotation and translation. Include off-centre pixels and missing depth so wrong axes, principal point, transform direction, and invalid-point handling are visible. Do not construct expected outputs by calling the production transform.
- **Public command:** Use a tiny generated export to exercise source-ID pairing, millimetre conversion, calibration/pose loading, useful malformed-input errors, and artifact/report contracts. Test outputs or exit status, not private collaborators. A fixture is not a substitute for the real sample run.
- **Real sample:** Run the same command in a clean detached candidate checkout against the pinned local sample and inspect the complete report and artifact metadata. Verify reference/held-out separation and comparable physical support. The independent reviewer verifies the evidence and quotes any remaining gap. A `pass` verdict means the diagnostic gates above were met without pose refinement.

## Out of Scope

RGB pairing or fusion; recent export variants; final phone reconstruction; confidence weighting; IMU fusion; pose optimization; cloud densification; loop closure; absolute scale checks; objects, changes, and viewer. Do not claim final assignment coverage from this ticket.

## Further Notes

Development sample: [8653a2142b, pinned upstream revision](https://github.com/gisbi-kim/strayscanner-ros2bag-converter/tree/7874453c431367f2ebff2ff2b69ed06073f688f6/sample_data). Local ZIP SHA-256: `522ae1afe66cea3a8b95b8cdf4b258d6433961b4fafe08fa60695d37aec309dd`. Reference: [Stray Scanner export format](https://github.com/strayrobots/scanner/blob/main/docs/format.md). The sample has one shared calibration matrix and 412 matched depth/pose IDs. One video packet is not displayed by FFmpeg; colour correspondence remains to be verified separately. The ordinary-phone pilot is independent of this ticket.
