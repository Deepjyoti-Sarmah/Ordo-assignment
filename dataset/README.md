# Loading supermarket SfM exports (T5)

`load_scene(path)` in `dataset/scene.py` reads a scene-v1 manifest or
`inventory.json`. It materializes the path, objects and evidence metadata in file
order. Use `Scene.path`, `SceneObject.position` and `SceneObject.aabb` with
`Scene.units`. The loader never rescales coordinates or changes axes. An SfM
`path_sfm` requires the explicit units `SfM units (scale unknown)` and cannot
coexist with `path_m`. A legacy manifest without an SfM marker or declared units
defaults to `m`.

**The inventory's `_m` keys are legacy names, not unit declarations.** The
supermarket inventories use `path_m`, `position_m`, and `aabb_m` even though their
coordinates are in SfM units. They declare `length_units: "sfm"`, which also
requires explicit scale-unknown units. The Python `_m` aliases remain available
for existing callers; they return unconverted values in `Scene.units`.
This is the only case where a scale-unknown manifest may use `path_m`: it must
declare `length_units: "sfm"` (what `ordo objects --walk` writes). A
scale-unknown manifest with `path_m` and no `length_units` is rejected; use
`path_sfm`. An SfM walk `scene.json` must use `path_sfm` even if it declares
`length_units`.

### Unit declarations must agree

A scale-unknown export states its units in several places. Verification fails,
naming the file and the units it found, if any of them contradicts
`SfM units (scale unknown)`. It never assigns the scene's units over a metric
declaration. The accepted producer declarations are the ones in
`ordo/walk_run.py`, `ordo/sfm_outputs.py` and `ordo/inventory.py`:

| Where | Required |
| --- | --- |
| `scene.json` | `units` = `SfM units (scale unknown)`, path key `path_sfm`; any units named in `title` must be `sfm` |
| walk `ledger.json` | `world` = `floor-aligned output frame, +Z up, floor z = 0, units sfm` (frame prefix and exactly `units sfm`) |
| joint `ledger.json` | `ordo sfm` writes no `world` here; if present, the same rule applies. Each sibling walk ledger must satisfy the walk rule |
| `cloud.ply` | Header comments together declare exactly `units sfm` |
| `trajectory.csv` | Columns `x_sfm,y_sfm,z_sfm`; `x_m` columns are reported as a units contradiction |
| `inventory.json` | `length_units` = `sfm`; units named in `title` or `capture.coordinate_frame` must be `sfm` |

`declared_length_units(text)` in `scene.py` reads free text. `units <word>` names
that unit; `m`, `metre(s)`, `meter(s)` and `metric` all count as metres,
and so does any standalone metre word anywhere in the text. This is
deliberately strict: a comment such as "not metric" is also rejected. The
producer never writes one. The JSON Schema mirrors the `path_m` rule.

`verify_dataset(path)` in `dataset/verify.py` returns the loaded scene and, for
an SfM export, its walk data. Pass the export directory or its `scene.json`.
Pass the `inventory.json` file itself to check an inventory. The default CLI
input remains the example manifest.

- The SfM exports use the floor-aligned output frame, with +Z up and floor at
  z = 0. The walk ledger supplies OpenCV fisheye intrinsics by view, per-frame
  timestamps in seconds and row-major optical-camera-to-world poses. A null
  pose means an unregistered view, not an identity transform. The joint ledger
  names its sibling walks; verification checks their ledgers, not just the
  joint summary. Keep the producer's walk directory names: the CSV identifies
  its source walks by name. Sibling names cannot escape the common output directory.
- `trajectory.csv` must match the reference-view poses and manifest path in
  export order, at the producer's six-decimal CSV precision. The scene, ledger
  and trajectory are materialized. `cloud.ply` is scanned in bounded batches;
  the result exposes a file-backed `walk.cloud.points()` XYZ iterator in the
  same frame and units. The PLY check is deliberately scoped to the producer's
  binary little-endian point layout, with or without RGB. It checks the exact
  payload length and all XYZ values, not colour or support quality.
- Verification checks the inventory fields read by the loader, including the
  shape of positions and boxes and safe evidence paths. It does not open
  evidence images, check their digests or redaction, or validate detections.
  No metric scale, reconstruction accuracy, external floor alignment or visual
  quality was established. No media were copied or uploaded.

## Local acceptance evidence

Run from the checkout containing this code. These commands read the original
exports in the main checkout, and write only count summaries and timings to the
ignored evidence directory:

```bash
root=/home/deepjyoti/Documents/Assigment/Ordo-assignment
out="$root/.orchestration/score-gaps/dataset-sfm"
mkdir -p "$out"
for name in mono stereo_gs stereo_rs joint; do
  /usr/bin/time -f 'elapsed=%e s; exit=%x' uv run --locked python dataset/verify.py \
    "$root/.orchestration/ordo-run/$name" >"$out/walk-$name.txt" 2>&1 || exit $?
done
for name in mono stereo_gs stereo_rs; do
  /usr/bin/time -f 'elapsed=%e s; exit=%x' uv run --locked python dataset/verify.py \
    "$root/.orchestration/objects-$name/inventory.json" >"$out/inventory-$name.txt" 2>&1 || exit $?
done
rg -H '^(valid|elapsed)' "$out"/{walk,inventory}-*.txt
```

All seven commands exited 0 under the stricter unit rules. Each reported
`SfM units (scale unknown)`. No real file needed a relaxed rule: every walk
ledger declares `world` = `floor-aligned output frame, +Z up, floor z = 0, units
sfm`, every `cloud.ply` comment ends `; units sfm`, every trajectory uses
`x_sfm`, every walk scene uses `path_sfm`, and every inventory declares
`length_units: "sfm"` with `capture.coordinate_frame` ending `units sfm`.

| Input | Path points | Objects | Walk ledgers | CSV rows | PLY vertices | Wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mono walk | 399 | 0 | 1 | 399 | 168,030 | 0.29 |
| stereo_gs walk | 431 | 0 | 1 | 431 | 3,564,233 | 2.00 |
| stereo_rs walk | 456 | 0 | 1 | 456 | 1,104,454 | 0.91 |
| joint export | 1,286 | 0 | 3 | 1,286 | 5,443,559 | 3.24 |
| mono inventory | 200 | 84 | — | — | — | 0.30 |
| stereo_gs inventory | 216 | 50 | — | — | — | 0.22 |
| stereo_rs inventory | 228 | 41 | — | — | — | 0.21 |

As a negative check, I copied the mono walk to a scratch directory and changed
one declaration at a time. The verifier then failed with exit 2 and named the
file. The changes were: ledger `world` to `units m`, the PLY comment to
`units m`, and `path_sfm` to `path_m`. The scratch copy was then deleted.

The generated test fixture uses a binary PLY, exact camera centres and fisheye
parameters. The tests feed malformed inputs through the public loader and
verifier, including each unit contradiction above. They do not rely on the
local captures. The new unit tests fail when run against the rejected
candidate `751c796` (18 failures, 1 error) and pass here.

All pinned checks passed. `dataset/scene.py`, `dataset/verify.py` and
`dataset/test_scene.py` are now in the `[tool.ruff]` and `[tool.pyright]`
include lists, so the default commands cover them:

| Command | Reported time (s) | Result |
| --- | ---: | --- |
| `uv run --locked ruff check` | 0.05 | Pass |
| `uv run --locked ruff format --check` | 0.05 | Pass (55 files) |
| `uv run --locked pyright` | 32.76 | 0 errors (55 files) |
| `uv run --locked python -m unittest discover -s dataset -p 'test_*.py'` | 0.63 | 35 tests passed |
| `uv run --locked python -m unittest discover -s tests` | 102.37 | 181 tests passed |

The unchanged `dataset/test_schema.py` stays outside the include lists. It has
pre-existing strict Pyright errors around `jsonschema` library typing. Its
runtime tests pass in dataset discovery.
