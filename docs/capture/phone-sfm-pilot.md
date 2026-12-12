# Ordinary-phone RGB SfM pilot

Run locally; the input video and generated frames/database/models stay in the output directory and must not be committed or uploaded. No geometry package is required. Requires `ffmpeg` and `ffprobe`; COLMAP CPU executable is optional for sampling, required for reconstruction. Example:

```sh
python3 scripts/phone/sfm_pilot.py /private/path/walk.mp4 --output /private/path/sfm-run --interval 1.0 --max-frames 120
```

Frames use a fixed source-time sampling grid; `frames.json` records each exact requested source time and filenames encode it. COLMAP uses CPU SIFT and exhaustive matching, then writes its sparse model, `sparse.ply`, text camera/image poses, and `registration.json` counts. Registration of fewer than two images is rejected. Camera translations and cloud coordinates are **unscaled arbitrary SfM units**; only apply metric scale after measuring a known length. Repeated/poorly textured imagery, motion blur, rolling shutter, or changing exposure can prevent registration. This pilot has not been validated on final walk footage. COLMAP options and output formats may vary by version. Keep runs small on memory-limited machines.

## Final walk capture protocol

- Wear a stable camera aimed wide/rearward; lock the same 1x physical lens and orientation throughout. Avoid switching lenses or digital zoom.
- Obtain consent, avoid identifiable people/private screens, and redact sensitive imagery before sharing any derived data. Keep original video and all outputs local/private.
- Prefer textured, well-lit fixed surfaces. Walk smoothly with deliberate lateral/forward parallax; do not merely rotate in place. Leave fixed scene anchors visible across views.
- Record a same-scene repeated loop, plus one deliberately controlled object change; keep the rest of the scene stationary and note what changed.
- Include a visible known-length scale reference. Independently tape and record three distinct check lengths, at least one longer than 5 m; do not use checks to fit the reconstruction. Log marker identities, measured lengths, and endpoints.
- Log start/end points, route, timestamps, lens/settings, scale-reference placement, check endpoints, and the controlled change. Keep this log free of private imagery and credentials.
