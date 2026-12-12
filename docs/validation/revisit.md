# Synthetic revisit validation (issue #13)

This media-free check accepts already-corresponded XYZ points in metres. It fits the rigid B-to-A transform using **all** declared fit anchors with a proper-rotation Kabsch/orthogonal-Procrustes solution; it never scales. Fit and held-out anchor names must be unique and disjoint, and neither set may contain the evaluated object ID. The fit requires at least three anchors, rejects ill-conditioned support, and at least three distinct held-out anchors are scored without fitting. Reports expose every held-out anchor name and residual; observation records require source capture ID, source frame ID, and object ID.

Thresholds are finite and strictly positive, supplied to the public function before movement is assessed. Frozen defaults are 3 cm held-out RMS, 5 cm maximum held-out residual, and 8 cm minimum detectable displacement. A failed held-out gate prevents displacement evaluation. Otherwise uncertainty is conservatively defined as held-out RMS plus maximum residual; a displacement must exceed both the minimum and twice that uncertainty. Smaller changes are inconclusive, never evidence of no change. These are synthetic diagnostic defaults, not empirically calibrated uncertainty or real-data acceptance thresholds.

Observation state is explicit: `observed` requires a finite metric point, `absent` records an observed absence, and `unobserved` means unknown/occluded. Neither absence state is converted into a point or forced displacement; comparisons involving either return inconclusive. A pass only means the synthetic measured displacement clears the stated gates.

Run the public-interface fixtures:

```sh
python3 -m unittest discover -s tests -p 'test_revisit_check.py' -v
```

Fixtures independently prescribe a 90-degree Z rotation, translation, and a 20 cm motion. They exercise all fit anchors, disjoint held-out residual reporting, ill-conditioning, held-out failure, object-anchor exclusion, malformed vectors and identities, positive finite thresholds, explicit absence/unobserved states, and the uncertainty gate. Fixture pass demonstrates implementation behavior only. No real data was read; real alignment, uncertainty, visibility, and physical changes remain unverified.
