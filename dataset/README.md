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

All seven commands exited 0 and reported `SfM units (scale unknown)`:

| Input | Path points | Objects | Walk ledgers | CSV rows | PLY vertices | Wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mono walk | 399 | 0 | 1 | 399 | 168,030 | 0.49 |
| stereo_gs walk | 431 | 0 | 1 | 431 | 3,564,233 | 3.01 |
| stereo_rs walk | 456 | 0 | 1 | 456 | 1,104,454 | 1.15 |
| joint export | 1,286 | 0 | 3 | 1,286 | 5,443,559 | 4.15 |
| mono inventory | 200 | 84 | — | — | — | 0.40 |
| stereo_gs inventory | 216 | 50 | — | — | — | 0.24 |
| stereo_rs inventory | 228 | 41 | — | — | — | 0.29 |

The generated test fixture uses a binary PLY, exact camera centres and fisheye
parameters, plus malformed inputs tested through the public loader and verifier.
It does not rely on the local captures.

All pinned checks passed:

| Command | Reported time (s) | Result |
| --- | ---: | --- |
| `uv run --locked ruff check` | 0.07 | Pass |
| `uv run --locked ruff format --check` | 0.05 | Pass |
| `uv run --locked pyright` | 38.23 | Pass |
| `uv run --locked python -m unittest discover -s dataset -p 'test_*.py'` | 0.702 | 26 tests passed |
| `uv run --locked python -m unittest discover -s tests` | 87.461 | 181 tests passed |

The pinned Ruff/Pyright selections do not directly cover these files, so each
command was also run with `dataset/scene.py dataset/verify.py dataset/test_scene.py`
appended; all three passed. The unrelated, unchanged `dataset/test_schema.py`
has pre-existing strict Pyright errors around `jsonschema` library typing.
Its runtime tests passed in dataset discovery.
