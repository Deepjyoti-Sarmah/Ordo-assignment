# First reconstruction: local reproduction

Use `uv` (CI uses 0.9.16) and Python 3.13. `uv sync --locked --python 3.13` installs the locked runtime and check dependencies. The tests generate their own tiny depth exports; they do not fetch capture media.

## Sample and command

Download [`8653a2142b.zip`](https://github.com/gisbi-kim/strayscanner-ros2bag-converter/blob/7874453c431367f2ebff2ff2b69ed06073f688f6/sample_data/8653a2142b.zip) from upstream revision `7874453c431367f2ebff2ff2b69ed06073f688f6`. Verify its SHA-256 (`522ae1afe66cea3a8b95b8cdf4b258d6433961b4fafe08fa60695d37aec309dd`) with `sha256sum` before extracting locally. Keep the extracted directory named `8653a2142b` (the recipe is selected by this name, which does not authenticate the input). Replace the capture path below with the local absolute path if needed.

```bash
uv run --locked --python 3.13 python -m ordo reconstruct \
  --capture /home/deepjyoti/Documents/Assigment/Ordo-assignment/data/external/stray-scanner/8653a2142b \
  --output .orchestration/evidence
```

`cloud.ply` is binary little-endian, uncoloured XYZ in native world metres. The sample cloud exports three views; the reader still validates all depth/pose records. `report.json` counts exported valid/omitted pixels and lists the wall and feature measurements separately. Other legacy exports produce a cloud but do not have a geometry recipe. Keep the ZIP, extracted capture, and output local; do not attach them to public issues or CI artifacts.

For the dense coloured map, pose ledger, RGB pairing evidence, floor fit and top-down plan, see [`ordo map`](validation/dense-map.md).

## Coordinates and evidence

- The reader joins literal six-digit source IDs between `odometry.csv` and `depth/*.png`. The [legacy format](https://github.com/strayrobots/scanner/blob/e90e1a8f75041c516e9cfc1b5df3e048e1985cd3/docs/format.md) uses 16-bit grayscale axial depth in millimetres; zero means no usable depth. The shared matrix comes from the ARKit camera image domain. The sample's recorded image domain is 1920×1440 (confirmed from video stream dimensions, not the principal point). With matching field of view and integer-indexed pixels, multiply `(fx, cx)` by `depth_width / 1920` and `(fy, cy)` by `depth_height / 1440`. The pipeline does not open the RGB stream.
- The [legacy odometry encoder](https://github.com/strayrobots/scanner/blob/e90e1a8f75041c516e9cfc1b5df3e048e1985cd3/StrayScanner/Helpers/OdometryEncoder.swift) stores `q_WA * q_AC`, where `q_AC` is a half-turn about camera X. Thus the exported pose already maps the optical camera frame (+X right, +Y down, +Z forward) to the ARKit world. Do not apply the half-turn again. Project axial depth along `((u-cx)/fx, (v-cy)/fy, 1)`, then apply the recorded rotation and metre translation. No pose refinement or world rescaling is applied.
- The fixed recipe uses a broad, uninterrupted wall visible during the sweep through frames `000220`, `000225`, and `000230`, away from the foreground returns at the image boundaries. The windows cover the same wall interior and were selected by physical coverage, not wall gate residuals. `window_uvuv` stores zero-based `(left, top, right, bottom)` with exclusive right/bottom. `000220` alone fits the plane. The report lists median and p90 absolute distances, reference-plane tangent support bounds, and each camera centre's distance from the reference. The common tangent extent is the intersection of projected patch bounding boxes, a coverage diagnostic, not an exact polygon overlap or point correspondence. At least one held-out camera must be ≥10 cm from the reference and each held-out p90 must be ≤5 cm.
- The separate feature gate needs the same distinct static point independently identified in all three views, valid depth at each identification, and maximum pairwise separation ≤10 cm. The chosen wall is largely featureless in depth; the foreground returns do not establish a match in all three views. The report leaves the feature pixels and measured separations null rather than treating patch centres or nearest points on the wall as correspondences.

The current sample report is **inconclusive**: held-out frames `000225` and `000230` are about 15.89 cm and 28.63 cm from `000220`, with wall p90s of 0.34 cm and 0.77 cm. The wall gate passes, but the feature gate is unmeasured. This blocks the geometry milestone; it does not establish that the capture is unusable elsewhere. A complete report returns exit 0 even when a gate fails or is inconclusive. An input or execution error returns nonzero. `pass` requires both gates; `fail` records a measured gate failure, and `inconclusive` records missing or insufficient evidence when no gate failed. Neither passing these diagnostics nor reconstructing the sample measures absolute scale accuracy.
