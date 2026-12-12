# Inspecting a local phone reconstruction

Run against a private P01 output directory; this reads only text metadata and never reads image/media files:

```sh
python3 scripts/phone/preview.py /private/path/sfm-run --output /private/path/phone-preview.ply
python3 scripts/phone/preview.py /private/path/sfm-run --output /private/path/phone-preview-with-points.ply --points
```

The preview validates `frames.json`, `registration.json`, and COLMAP `model.txt/images.txt`, matching registered names and source timestamps. Only registered images produce camera-centre vertices; their order is source time, not image ID, and unregistered samples are never interpolated. COLMAP world-to-camera quaternion and translation are converted with `C = -Rᵀt`. `--points` additionally reads the text `points3D.txt`; binary PLY/model input is not used. Output is a small ASCII PLY, with orange camera centres and source-colored sparse points.

The report states registered/sample coverage and coordinate units. SfM coordinates are unscaled arbitrary units and are not asserted to be metric or gravity-aligned. Do not put these coordinates in metric-only `scene.json` `path_m`. This tool does not reconstruct, align, or validate unseen frames. Keep capture data and outputs local; do not commit media or real capture artifacts. The output must be outside the input run (including through symlinked directories); existing output paths and symlink destinations are never overwritten. Sparse-point export streams at most 100,000 rows and validates positive IDs, finite float32-range coordinates, colors, finite nonnegative reprojection errors, and paired nonnegative track entries. Manifest timestamps must be finite and nonnegative and are compared without float rounding; names are validated consistently across manifests with row/field diagnostics. Output is rejected if its resolved destination is an unignored Git path or already exists, including when reached through a symlinked parent. Manifest mismatch errors identify differing names or timestamps. Synthetic fixture tests: `python3 -m unittest tests.test_phone_preview -v`.
