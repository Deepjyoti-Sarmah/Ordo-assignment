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
