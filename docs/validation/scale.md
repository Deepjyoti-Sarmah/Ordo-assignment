# Scale and tape-check validation

## Synthetic CLI demonstration

Run from the repository root:

```sh
python3 scripts/measure_scale.py \
  --endpoint a,0,0,0 --endpoint b,2,0,0 \
  --endpoint c,10,0,0 --endpoint d,12,0,0 \
  --endpoint e,20,0,0 --endpoint f,22.4,0,0 \
  --endpoint g,30,0,0 --endpoint h,36,0,0 \
  --fit fit,a,b,4 \
  --check short,c,d,4 --check mid,e,f,4.4 --check long,g,h,12 \
  --return-state unmeasured \
  --return-reason 'no independently confirmed same-location return'
```

The endpoint coordinates are explicitly supplied in model units, with unique IDs. The named `fit` pair alone determines scale: 4 metres / 2 model units = 2 m/model unit. The three held-out references are disjoint from the fit and one another. The deliberately altered `mid` span predicts 4.8 m against a 4.4 m tape value, yielding +40 cm signed error and 40 cm absolute error. The 12 m `long` reference meets the strictly-greater-than-5 m check requirement. Check lengths are never used to adjust scale. These are constructed values demonstrating arithmetic and validation only, not empirical accuracy evidence.

To run CLI tests: `python3 -m unittest discover -s tests -v`.

## Evidence and provenance for real results

This document reports synthetic inputs only; no capture media or measured field data was used. A real validation report must record the reconstruction/model provenance, model units and coordinate convention, endpoint IDs and positions, tape measurement provenance (including who/when/how and uncertainty), the single selected fit reference, all three disjoint withheld references, and the exact command/output. Preserve signed errors (predicted minus tape) and absolute errors in centimetres. Identify any withheld error intentionally introduced in a synthetic exercise; never describe synthetic results as independent accuracy claims.

A return drift is reportable only where start/end observations are independently confirmed to be the same physical location. State whether the camera-centre distance is before or after loop optimization (and report both if available). Otherwise report drift as unmeasured and give the reason; absence of a verified return does not prevent scale/check reporting.

## ESTIMATED metric scale for Ordo's supermarket map (priors, not a measurement)

Ordo's joint SfM map has no measured scale: no stereo baseline and no tape length was supplied. This section **estimates** metres per SfM unit from independent priors. Each prior pairs a quantity measured in the map with an assumed real-world range. Every number below is ESTIMATED. None has been checked against a tape or a known baseline. The exact fix is still Ordo's physical stereo baseline (see [How to apply](#how-to-apply)).

Run (reads the private run outputs; writes JSON only):

```sh
uv run --locked python scripts/benchmark/scale_priors.py \
  --run .orchestration/ordo-run --objects-root .orchestration \
  --output .orchestration/score-gaps/scale
```

Output: `.orchestration/score-gaps/scale/scale_priors.json` (Git-ignored). The run takes about 2 minutes on 4 threads. Synthetic tests are in `tests/test_scale_priors.py`: each estimator recovers a known scale of 2.0 m/unit, and the tests cover the consensus math (weighted mean, χ², outlier removal, Birge inflation, pooling).

### Method

- **Uncertainty model.** An assumed range [low, high] is read as the central 95% of a log-normal, so σ_log = ln(high/low)/3.92. Each measurement's own σ_log is added in quadrature. Every interval below is 95%.
- **Camera height.** The median camera z above the fitted floor (z = 0). The local floor under the cameras, from the joint dense cloud, sits −0.03 to −0.07 units from the plane. That offset is added as a systematic σ, not applied as a correction.
- **Stereo baseline.** The median left/right camera-centre distance from the rig-constrained poses in `ledger.json`. Its σ is the gap between the rig value and the unconstrained per-frame value, plus the per-frame scatter. The GS and RS rigs are different devices, so each rig stays a separate prior.
- **Shelf height.** For each detected shelf section, the walk's own cloud inside the section's xy box is binned in z. The top is where point density first drops below 25% of the body density. Unlike a high percentile, this is unbiased for an evenly filled shelf face and ignores sparse ceiling points. The prior uses the median over sections.
- **Aisle width.** At each moving camera position, take a horizontal slice of the walk's cloud from 0.3 to 0.9 camera heights, ±0.15 camera heights along the heading. Width is the sum of the 5th-percentile lateral distance on each side. The prior uses the median over frames. Every threshold scales with camera height, so the method does not depend on scale.
- **Walking speed.** The median horizontal speed over 1 s windows, using sampled-frame timestamps (3 Hz from 30 fps video).
- **Basket and fridge (diagnostic only).** These use detector boxes from the object inventory. Those boxes are loose 5–95% extents of back-projected masks, and the mono basket box lies below the floor. Fridge type (upright or chest) is also unverified. These two priors are reported but never enter the consensus. This rule was fixed before looking at the numbers.
- **Consensus.** Inverse-variance mean in log scale. While more than two priors remain, the prior with the largest leave-one-out pull is dropped if |pull| > 2. If χ²/dof > 1, σ is inflated by the Birge ratio. For the joint map, the walks are pooled per prior kind. The assumed range is shared, so pooling shrinks only the measurement part of σ, never the assumption part.

### Joint map (one frame, one scale)

| Prior | Value (SfM units) | Assumed range (assumption) | Implied m / unit [95%] | In consensus |
| --- | --- | --- | --- | --- |
| Camera height | 0.711 (mono 0.622, GS 0.743, RS 0.714) | 1.2–1.7 m: chest to head mount (sternum ≈ 0.72 × stature, eyes ≈ 0.93 × stature, adult stature 1.55–1.85 m) | 2.01 [1.64, 2.46] | yes |
| **Stereo baseline, GS rig** | **0.05174** (rig); 0.0540 unconstrained median | 5–13 cm, compact or wearable stereo (RealSense D435 5 cm, ZED Mini and human IPD ≈ 6.3 cm, ZED 2 12 cm). Weak. | 1.56 [0.96, 2.53] | yes |
| **Stereo baseline, RS rig** | **0.03706** (rig); 0.0375 unconstrained median | same | 2.18 [1.34, 3.52] | yes |
| Shelf top height | 1.282 (mono 1.330, GS 1.331, RS 1.234; 161 sections) | 1.5–2.4 m, gondola 1.37–2.13 m (54–84 in) up to about 2.4 m wall bays | 1.48 [1.16, 1.88] | yes |
| Aisle width | 0.975 (mono 1.078, GS 0.971, RS 0.817; 545 frames) | 1.2–2.4 m, secondary 1.2–1.5 m to main 1.8–2.4 m aisles | 1.74 [1.19, 2.55] | yes |
| Walking speed | 0.336 units/s (mono 0.340, GS 0.325, RS 0.338) | 1.2–1.4 m/s, typical adult walking speed | 3.85 [3.43, 4.33] | **outlier** (pull +8.6) |
| Basket long side | 0.48 (5 detector boxes) | 0.40–0.50 m hand basket | 0.93 [0.41, 2.13] | diagnostic only |
| Fridge top | 1.04 (2 detector boxes, mono) | 1.8–2.1 m upright display fridge | 1.87 [0.89, 3.92] | diagnostic only |

**Consensus (ESTIMATED): 1.78 m per SfM unit, 95% interval 1.54–2.05 (±7% at 1σ).** This uses camera height, both baselines, shelf height and aisle width: χ² = 4.6 on 4 dof, p = 0.33, Birge ratio 1.07 (applied).

**Consistency verdict.** The geometric priors agree within their errors. Walking speed is the only outlier. With it included, χ² = 79 on 5 dof (p ≈ 10⁻¹⁵), and the all-in mean (2.76 m/unit) would make the GS baseline 14 cm and the camera 2.0 m above the floor. A likely reason is that the 1.2–1.4 m/s range describes open-walkway walking, not filming in a supermarket. At the consensus scale the wearer moved at 0.60 m/s. I kept the requested range and let the check reject it rather than tuning it afterwards. Before speed was removed, the full-set pulls for shelf height (−5.5) and camera height (−3.4) were dragged by speed. After removal, every remaining prior fits.

### Per walk

| Walk | Camera height | Baseline | Shelf height | Aisle width | Walking speed | Consensus [95%] | Excluded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mono | 2.30 [1.75, 3.01] | — | 1.43 [1.11, 1.84] | 1.58 [1.10, 2.26] | 3.82 [3.27, 4.45] | 1.47 [1.20, 1.82], p = 0.66 | speed, camera height |
| stereo_gs | 1.92 [1.54, 2.39] | 1.56 [0.96, 2.53] | 1.43 [1.11, 1.83] | 1.75 [1.22, 2.49] | 3.99 [3.20, 4.98] | 1.68 [1.45, 1.95], p = 0.35 | speed |
| stereo_rs | 2.00 [1.65, 2.42] | 2.18 [1.34, 3.52] | 1.54 [1.21, 1.96] | 2.08 [1.43, 3.02] | 3.84 [3.28, 4.48] | 1.87 [1.61, 2.16], p = 0.30 | speed |

**Do the stereo walks agree?** Yes, within error. GS gives 1.68 [1.45, 1.95] and RS gives 1.87 [1.61, 2.16]; the intervals overlap and the ratio is 1.11. They share assumed ranges, so this check is weaker than independent data would give.

A direct, scale-free check of the shared frame: shelf tops measured separately in each walk's cloud agree to within 0.03% between mono and GS (1.330 and 1.331 units). RS reads 7% lower, from a noisier cloud. Aisle widths differ more (mono 1.11× GS, RS 0.84× GS), partly because the walks cover different aisles and partly because RS stereo noise sits close to the camera.

The mono camera is lower (0.622 against 0.71–0.74 units). At the consensus scale that is 1.10 m, below the assumed chest range. That is why mono's camera-height prior is dropped in its per-walk consensus. A waist or low chest mount would explain it; no one has verified the mount.

### How to apply

- **Rescale factor (recommended).** Multiply every `*_sfm` length by **1.78** (95% 1.54–2.05). Keep the label ESTIMATED.
- **Equivalent `--baseline-m`.** `ordo sfm` sets `metres_per_unit = baseline_m / 0.0517422` (the GS rig baseline in SfM units). The consensus is therefore equivalent to `--baseline-m 0.092 --baseline-walk stereo_gs` (95% 0.080–0.106 m). The RS equivalent is 0.066 m (0.057–0.076). Caution: the pipeline then reports scale `metric`, with source "stereo baseline … (supplied)". That label would misdescribe an estimate, so any such run must be relabelled by hand.
- **When Ordo provides the real baseline,** pass it to `--baseline-m`, and discard this estimate. The two physical baselines should then have a ratio of about 1.40 (GS/RS in SfM units). If the GS baseline falls outside 8–11 cm, one of the priors above is wrong.

### Example quantities at the ESTIMATED scale

Each uses the consensus scale, with its 95% interval in brackets. The map's own measurement spread is not added.

| Quantity | SfM units | Metres (ESTIMATED) |
| --- | --- | --- |
| Aisle width (GS walk, median free width) | 0.971 | 1.72 [1.50, 1.99] |
| Shelf top height (GS walk, median over 49 sections) | 1.331 | 2.36 [2.05, 2.72] |
| Walk length, mono (132.7 s) | 44.79 | 79.5 [69.0, 91.6] |
| Walk length, stereo_gs (143.3 s) | 45.23 | 80.3 [69.7, 92.5] |
| Walk length, stereo_rs (151.7 s) | 48.39 | 85.9 [74.5, 99.0] |

The aisle and shelf values were also inputs to the consensus, so they show what the scale implies; they do not check it independently.

### Caveats

- These are priors, not measurements. The interval is only as good as the assumed ranges. Shelf and aisle ranges are generic retail figures, not this store's.
- Shelf tops come from detector footprints. Overstock or signage above a shelf would raise the measured top. A top cut short by the rectified stereo field of view cannot be ruled out, but the mono sparse cloud, which uses the full fisheye, gives the same top (1.330 against 1.331).
- Aisle width measures the nearest obstacle on each side. Products, carts or shoppers in the slice narrow it.
- Walking speed was rejected by the consistency check. It was not removed by hand.
- Mount height, rig hardware and fridge type are unknown. No human reviewed the detector boxes used for shelf footprints.

## Floor-tile check (attempted; INCONCLUSIVE)

This was an attempt to measure the map's scale independently of the priors above. The method: measure the floor-tile pitch in SfM units, then divide a standard tile size by it. **It produced no measurement.** The ESTIMATED scale above stands unchanged and unconfirmed.

Run (reads the private run outputs; writes JSON only):

```sh
uv run --locked python scripts/benchmark/floor_tiles.py \
  --run .orchestration/ordo-run --output .orchestration/score-gaps/floor-tiles
```

Output: `.orchestration/score-gaps/floor-tiles/floor_tiles.json` (Git-ignored). The run takes about 15 minutes on 4 threads. Synthetic tests are in `tests/test_floor_tiles.py`. A generated tiled floor with a known pitch is recovered to within 1% from a point-cloud raster and to within 2% from a ray-traced OpenCV-fisheye image warped back to the floor. The tests also cover rectangular tiles (both pitches, not harmonics), a featureless floor (low correlation), fisheye projection against OpenCV, occlusion masking, and the candidate table.

### Do tiles exist?

Yes. Native-resolution mono crops of the aisle floor show a light, square-tiled floor with faint grout lines. Where the camera looks across an open area, the grid is plainly visible to the eye. Brown strips run along some shelf bases. The grout contrast is very low: a few grey levels, close to the JPEG block noise and the motion blur.

### Method

- **One estimator for both paths.** The top-down raster is high-passed (Gaussian σ = 0.25 × the largest pitch searched). For each orientation (2° steps, refined to 0.25°), it is projected onto the axis normal to one family of grout lines. The profile's autocorrelation gives the period: the smallest lag within 85% of the best correlation, so 2P is not reported as P. Axis B is searched within ±5° of axis A + 90°. A periodogram was tried first and dropped: narrow grout lines put more power in the 3rd–5th harmonics than in the fundamental, so the periodogram picked P/3.
- **Search range.** 0.12–0.75 SfM units, which covers 30 cm to 100 cm tiles at any scale from 1.3 to 2.5 m/unit.
- **Cloud.** The test uses the dense voxel clouds (0.0089-unit voxels) of GS, RS, joint and mono. Floor points are those within ±0.02 of the local floor height (the median z per 0.25-unit cell), binned into 0.01-unit cells and analysed in 2.4-unit windows that are at least 30% covered.
- **Images.** Every second sampled frame is used, from the reference view of each walk. The fisheye image is blurred (σ = 1.5 px, against JPEG blocks) and warped onto z = 0 with the ledger pose and the OpenCV-fisheye intrinsics. The patch covers 3 × 3 camera heights, centred 1.8 camera heights ahead, at camera height / 200 per cell. Cells are dropped when the ray meets the floor more than 4 camera heights away, or when the joint cloud's obstacles block the line of sight: shelves, fridges and people, meaning cells with at least 15 points between 0.12 and 2.5 units above the floor. A frame is analysed only if at least 15% of the patch remains.
- **Acceptance.** Both axes need an autocorrelation of at least 0.6. On a featureless synthetic floor the noise maximum reaches about 0.4 (the test bound is 0.5). The synthetic tiled floors score 0.8–0.9. The JSON also records every finite sample and a clustering check. That check counts the samples inside the densest ±6% pitch window and compares the count with what an even spread over the search range would give, which is what noise produces.

### Results

| Walk / method | Windows or frames analysed | Accepted (both axes ≥ 0.6) | Finite two-axis samples | Correlation (weaker axis), median / max | Densest ±6% pitch window (units) | Count vs. noise expectation |
| --- | --- | --- | --- | --- | --- | --- |
| cloud, stereo_gs | 1 window (26 at ≥10% coverage) | 0 | 1 | 0.36 / 0.36 | — | — |
| cloud, stereo_rs | 0 | 0 | 0 | — | — | — |
| cloud, joint | 2 windows (32 at ≥10% coverage) | 0 | 1 | 0.32 / 0.32 | — | — |
| cloud, mono (sparse) | 0 | 0 | 0 | — | — | — |
| images, mono | 56 of 200 frames | 0 | 19 frames (38 pitches) | 0.14 / 0.43 | 0.573 | 9 vs 2.5 |
| images, stereo_gs | 8 of 216 frames | 0 | 0 | — | — | — |
| images, stereo_rs | 27 of 228 frames | 0 | 0 | — | — | — |

No walk or method produced a pitch, so there is no per-candidate table of implied m/unit. In an exploratory run with coverage relaxed to 10%, the cloud windows gave pitches spread over the whole 0.12–0.75 search range at noise-level correlation (0.2–0.57).

**Why it failed.**
- **Cloud.** The tiled floor is nearly textureless. SGBM stereo reconstructs it in only about 5% of the floor cells, mostly next to shelf bases, so there is almost no floor to rasterise.
- **Images.** The aisle strip left after the occlusion mask is narrow: often less than two of the largest searched pitches across. One axis therefore often has no measurable period. Where both axes do have one, the grout signal is below the noise from JPEG compression, motion blur and specular streaks.
- **Stereo cameras.** The GS and RS reference views (856×480) look down at the floor less often than mono, and at lower resolution.

**One weak hint, not a result.** The mono image pitches are more concentrated than noise: 9 of 38 fall within ±6% of 0.573 units, where an even spread would put 2.5. If 0.573 units were a real tile pitch, only the 1.00 m candidate would fall inside the prior 95% interval (1.75 m/unit). The 0.80 m tile gives 1.40 and the 0.60 m tile gives 1.05. But every one of these samples failed the correlation acceptance (median 0.14). The value sits near the top of the search range, where an aisle-length texture or the shelf-base edges can also produce a period. The mono patches are also aisle-aligned, which can produce the same lag. This hint must not be used as a scale.

### Verdict

**Inconclusive.** Tiles exist, but this data does not yield a tile pitch with either method. Nothing here confirms or contradicts 1.78 m/unit (95% 1.54–2.05). The scale remains ESTIMATED.

### Verified and not verified

- Verified: the floor is tiled with visible grout lines, from native-resolution mono crops. Both pipelines recover a known pitch on synthetic data (unit tests). The fisheye projection matches `cv2.fisheye.projectPoints`. The real-data run completed on all three walks and the joint cloud.
- Not verified: the tile size of this store, and whether tiles are square. The grout and tile orientation relative to the aisles was not established. No human checked the warped views frame by frame; I looked at one aisle frame and one cloud window. The weak mono cluster at 0.573 units is unexplained.
- **What would make it work:** hand-picked frames where the camera looks across an open, well-lit tiled area (as in the mono crop where the grid is visible), at native resolution without JPEG recompression. Or, more simply, one tape measurement of a tile, which would fix the pitch's metric value directly. Ordo's stereo baseline remains the exact fix.
