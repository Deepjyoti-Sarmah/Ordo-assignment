# Ordo local viewer

A browser-only point-cloud viewer. No server upload, analytics, CDN, or external evidence calls. Start with `npm ci && npm run dev` and open the printed local URL. `npm run typecheck`, `npm run build`, and `npm run smoke` are repeatable checks.

A labeled synthetic demo is shown at startup. Choose a `.ply` to load ASCII or binary little-endian vertices with XYZ and optional RGB; choose a separate `scene.json` to add optional path and clickable object/evidence list. Neither file is required alongside the other. Drag to orbit, right-drag to pan, wheel to zoom; Top-down changes viewpoint. Manifest `image` paths are displayed only as text: images must be explicitly user-approved/redacted, and this viewer does not fetch them.

Manifest shape: `{ "version":1, "title":"...", "up_axis":"y", "path_m":[[0,0,0]], "objects":[{"id":"x","label":"Object","position_m":[0,0,0],"evidence":[{"frame_id":1,"caption":"..."}]}] }`. `path_m` and `objects` may be omitted. Coordinates are metres; paths/markers use the declared axis convention as input without automatic axis conversion.

PLY parsing materializes vertices in browser memory; point rendering is deterministically decimated to at most 1,000,000 evenly sampled vertices. Large inputs may still exhaust memory during parsing. Inputs are validated and malformed files report a status error. No capture media is bundled.

### Safe handling of very large ASCII clouds

Do not select a hundreds-of-MB ASCII PLY directly: browser `File.arrayBuffer()` materializes the entire source before display decimation. Instead create a separate reduced copy using the dependency-free streaming exporter:

```sh
node scripts/decimate-ply.mjs /path/to/cloud.ply /tmp/cloud-view.ply 500000
```

The exporter reads records line-by-line, validates the declared vertex count and XYZ, writes every Nth point to a new PLY, and leaves the source untouched. Output has a maximum near the requested count (stride sampling can be slightly under). It supports ASCII only, requires XYZ as the first three vertex properties, and outputs only vertex records; use on the uncoloured XYZ candidate. The resulting smaller file can be loaded normally. Viewer PLY loading itself still buffers its selected file fully.
