# Single-capture fallback demo run sheet (3–5 minutes)

**Fallback, not assignment completion.** Present only if the two-walk deliverable is unavailable. Keep the private capture, generated artifacts, and any identifying frames on the authorized local machine; do not upload or commit them. Do not show unrelated private input on screen.

## Before recording

- Use the authorized local copy of the single development capture and any locally generated cloud/report. The real output described here is an **uncoloured sample cloud reconstructed using recorded metric poses**. Its source poses/units are not an independent scale check. **Attempt 2 was inconclusive; the cloud is not yet an accepted artifact.** Say so before showing it; do not imply the inconclusive report validates alignment or scale.
- Keep the committed `dataset/example/scene.json` separate: it is a **synthetic manifest fixture with zero objects**, not an object annotation of the real capture and not evidence for the cloud. The viewer startup demo is separate and has a synthetic clickable marker; if shown, label it synthetic too. Neither is real capture evidence.
- Confirm no private paths, credentials, raw frame thumbnails, or identifying metadata are visible in terminals, reports, or desktop notifications. Show the actual failure/status rather than silently substituting a success-shaped result.

## Timed sequence and narration

**0:00–0:40 — Frame the scope.** “This is a bounded single-capture fallback. It is not the requested two-walk result. I will distinguish the real uncoloured sample reconstruction attempt from a separate synthetic viewer interaction.” State that independent tape checks, revisit evidence, real mapped objects/change, and verified RGB pairing are missing.

**0:40–1:35 — Show the real sample attempt (only if safely available).** Show the locally generated uncoloured cloud and its associated status/report, not the private source recording. Explain that the computation used recorded metric poses, but attempt 2 is inconclusive and the cloud is not accepted. Do not state a successful alignment, measured accuracy, validated metric scale, or RGB correspondence. If the rebuild is absent or has not passed, show the recorded attempt-2 inconclusive status and explain that no accepted geometry artifact is available; do not improvise a replacement cloud or claim a fresh rebuild passed.

**1:35–2:25 — Show the separate synthetic fixture.** Load `dataset/example/scene.json` in the local viewer if available. Point out that its path is illustrative and it has zero objects; it demonstrates manifest compatibility only. For clickable interaction, use the viewer's separate startup demo, whose marker/evidence are synthetic; do not imply the committed fixture contains that marker. Do not associate either synthetic example with the sample cloud or present either as a real observation.

**2:25–3:25 — Reproducibility checks.** Run the commands below from the repository root. Identify that schema validation and the dataset test suite require the installed `jsonschema` package; the scene loader itself uses Python stdlib. Report actual output/exit status. These validate the committed synthetic manifest contract and path guards, not reconstruction quality or private capture contents.

**3:25–4:10 — Evidence gaps and close.** State plainly: independent tape measurements/scale checks unavailable; second walk and revisit evidence unavailable; real object inventory and change analysis unavailable; RGB-to-frame pairing unverified. The single-capture output remains inconclusive/unaccepted. Do not claim assignment completion. End with the exact next evidence needed, without publishing private input.

## Exact repository checks

Run from the repository root (Python with `jsonschema` installed). Decode manifests with `dataset.scene.decode_json` before applying Draft 2020-12 validation: it preserves decimal tokens as `Decimal` and rejects NaN/infinity. Frame IDs follow the schema's mathematical safe-integer policy; fractional values are rejected even if binary floating-point would round them to an integer.

```sh
python3 -c 'from pathlib import Path; from jsonschema import Draft202012Validator; from jsonschema.validators import extend; from dataset.scene import decode_json, exact_integer; check=extend(Draft202012Validator, type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda checker, value: exact_integer(value) is not None)); s=decode_json(Path("dataset/schema/scene-v1.schema.json").read_text()); m=decode_json(Path("dataset/example/scene.json").read_text()); Draft202012Validator.check_schema(s); check(s).validate(m); print("schema valid; example valid")'
python3 -W error -m unittest discover -s dataset -v
python3 dataset/verify.py dataset/example/scene.json
```

Expected outcomes are schema and example valid, tests passing (including relative traversal and symlink escape rejection), and a valid-scene CLI line. If a command fails or the dependency is missing, report that failure; do not imply validation occurred. These commands do not run the reconstruction, accept the cloud, or verify the browser viewer. The viewer accepts `up_axis` but does not convert axes; path and position coordinates are used as given. `load_scene` eagerly reads, decodes, validates, and materializes the full manifest as tuples; it does not open referenced image files.

## Must remain marked unavailable

- Independent tape/ground-truth scale checks: **not available/not run**.
- Second walk and revisit evidence: **not provided**.
- Real object evidence and inter-visit change: **not collected/not evaluated**.
- Verified RGB pairing: **not established**.
- Accepted reconstruction artifact: **not yet; attempt 2 inconclusive**.
