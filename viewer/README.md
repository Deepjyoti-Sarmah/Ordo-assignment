# Ordo local viewer

A browser-only point-cloud viewer. No server upload, analytics, CDN, or external evidence calls. Start with `npm ci && npm run dev` and open the printed local URL. `npm run typecheck`, `npm run build`, and `npm run smoke` are repeatable checks. For actual-browser evidence checks, start Vite with `npm run dev -- --host 127.0.0.1`, then run `CHROMIUM_PATH="$HOME/.cache/ms-playwright/chromium-1254/chrome-linux64/chrome" npm run browser-smoke` in another terminal. The script generates a one-pixel synthetic PNG and invalid SVG in a temporary directory, uses only localhost, and cleans them up.

A labeled synthetic demo is shown at startup. Choose a `.ply` to load ASCII or binary little-endian vertices with XYZ and optional RGB; choose a separate `scene.json` to add optional path and clickable object/evidence list. Neither file is required alongside the other. Drag to orbit, right-drag to pan, wheel to zoom; Top-down changes viewpoint. Manifest `image` values are matched only by a safe basename against separately selected local PNG/JPEG/WebP files; matching is case-insensitive and ambiguous names, paths, traversal, and external URLs are not loaded. Images are displayed through browser object URLs and revoked when the capture/evidence selection changes. Choosing a file does not establish review or redaction: select only reviewed/redacted evidence. Unsupported or empty files are rejected; no HTML/SVG is rendered.

Object inventories from `python -m ordo objects` (see `docs/objects.md`) load as manifests: every instance is drawn as a coloured marker plus its world AABB wireframe. Click a marker in 3D (a click, not a drag) or its list entry to select it; the side panel shows class, ID, view count, position, and a frame navigator (Prev/Next and frame-ID chips) over its supporting frames with pose timestamp, review state, the selected local evidence image and its detection box. Select the run's `frames/*.jpg` files with the evidence picker. Image references may include a manifest-relative directory (`frames/frame-000123.jpg`); they still resolve only by unique basename against locally selected files, and references with `..`, empty segments, absolute paths or URLs never resolve.

Manifest shape: `{ "version":1, "title":"...", "up_axis":"y", "path_m":[[0,0,0]], "objects":[{"id":"x","label":"Object","position_m":[0,0,0],"evidence":[{"frame_id":1,"caption":"..."}]}] }`. `path_m` and `objects` may be omitted. Coordinates are metres; paths/markers use the declared axis convention as input without automatic axis conversion.

PLY parsing materializes vertices in browser memory; point rendering is deterministically decimated to at most 1,000,000 evenly sampled vertices. Large inputs may still exhaust memory during parsing. Inputs are validated and malformed files report a status error. No capture media is bundled.

To load an `ordo map` output directory (its `cloud.ply` and derived `scene.json`) and save a local screenshot, start Vite as above and run `VIEWER_URL=http://127.0.0.1:5173 CHROMIUM_PATH=... node scripts/load-capture.mjs MAP_DIR .orchestration/viewer.png`. It fails on any page error. Keep the screenshot local.

### Safe handling of very large ASCII clouds

Do not select a hundreds-of-MB ASCII PLY directly: browser `File.arrayBuffer()` materializes the entire source before display decimation. Instead create a separate reduced copy using the dependency-free streaming exporter:

```sh
node scripts/decimate-ply.mjs /path/to/cloud.ply /tmp/cloud-view.ply 500000
```

The exporter reads records line-by-line, validates the declared vertex count and XYZ, writes every Nth point to a new PLY, and leaves the source untouched. Output has a maximum near the requested count (stride sampling can be slightly under). It supports ASCII only, requires XYZ as the first three vertex properties, and outputs only vertex records; use on the uncoloured XYZ candidate. The resulting smaller file can be loaded normally. Viewer PLY loading itself still buffers its selected file fully.
