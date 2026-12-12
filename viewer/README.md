# Ordo local viewer

A browser-only point-cloud viewer. No server upload, analytics, CDN, or external evidence calls. Start with `npm ci && npm run dev` and open the printed local URL. `npm run typecheck`, `npm run build`, and `npm run smoke` are repeatable checks.

A labeled synthetic demo is shown at startup. Choose a `.ply` to load ASCII or binary little-endian vertices with XYZ and optional RGB; choose a separate `scene.json` to add optional path and clickable object/evidence list. Neither file is required alongside the other. Drag to orbit, right-drag to pan, wheel to zoom; Top-down changes viewpoint. Manifest `image` paths are displayed only as text: images must be explicitly user-approved/redacted, and this viewer does not fetch them.

Manifest shape: `{ "version":1, "title":"...", "up_axis":"y", "path_m":[[0,0,0]], "objects":[{"id":"x","label":"Object","position_m":[0,0,0],"evidence":[{"frame_id":1,"caption":"..."}]}] }`. `path_m` and `objects` may be omitted. Coordinates are metres; paths/markers use the declared axis convention as input without automatic axis conversion.

PLY parsing materializes vertices in browser memory; point rendering is deterministically decimated to at most 1,000,000 evenly sampled vertices. Large inputs may still exhaust memory during parsing. Inputs are validated and malformed files report a status error. No capture media is bundled.
