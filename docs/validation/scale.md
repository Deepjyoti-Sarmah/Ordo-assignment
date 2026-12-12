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
