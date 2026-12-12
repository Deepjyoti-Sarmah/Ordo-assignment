# Ordinary-phone RGB SfM pilot

One local CPU command after setup. Do not run this on user footage without explicit orchestration approval; this ticket uses generated fixtures only. Outputs and input video remain local and must not be committed or uploaded.

```sh
python3.12 -m venv .venv-phone
.venv-phone/bin/python -m pip install -r scripts/phone/requirements.txt
.venv-phone/bin/python scripts/phone/sfm_pilot.py /private/path/generated-walk.mp4 --output /private/path/sfm-run
```

Requires CPython 3.12, FFmpeg with `showinfo` and `-fps_mode`, and the pinned CPU PyCOLMAP wheel (`pycolmap==3.11.1`). No native COLMAP executable or GPU is used. `--interval` defaults to 1 second; `--max-frames` defaults to 120 and is capped there. In one sequential decode, each sample is the next available frame at or after its requested tick; no container-duration seek is used. Each `frames.json` row preserves both the requested tick and the decoded presentation time on FFmpeg’s input timeline. Images are bounded at 1280 px on the longest edge; extraction requests at most 3072 SIFT features per image. CPU matching uses five sequential offsets plus bounded longer offsets. Appearance-based loop detection is disabled, so neither revisits nor loop closure are verified. No network or vocabulary tree is used. The destination must be empty (or absent) and must not contain the source video. Output within the checkout is rejected unless its resolved path is Git-ignored; external paths are allowed. Symlinks are resolved before this check. Prefer `/tmp` or an ignored output directory. Failures identify the stage and never claim success without a registered model and nonempty PLY.

## Deterministic local smoke fixture

This tiny generated translated-texture fixture has no captured imagery and is not a substitute for real 3D parallax. To reproduce the CPU pipeline smoke run from the repository root:

```sh
.venv-phone/bin/python scripts/phone/generate_smoke.py /tmp/ordo-phone-p01-fixture
.venv-phone/bin/python scripts/phone/sfm_pilot.py /tmp/ordo-phone-p01-fixture/synthetic-parallax.mp4 --output /tmp/ordo-phone-p01-run --interval 1 --max-frames 6
.venv-phone/bin/python -c 'import json; r=json.load(open("/tmp/ordo-phone-p01-run/registration.json")); print(r["registered_images"], "/", r["sampled_frames"])'
```

On FFmpeg 9.0.2 and PyCOLMAP 3.11.1 the smoke run registered 5 of 6 samples and exported poses and a nonempty PLY. The exact registration count is not a cross-platform assertion. Both fixture and reconstruction outputs are outside the checkout. Generator requires only Python standard library and ffmpeg; do not check its outputs into Git.

The run writes sampled images and `frames.json` with requested and actual decoded source timestamps, a pycolmap database and sparse models, `model.txt` with camera/image pose exports, `sparse.ply`, and `registration.json` with selected-model registered image names/times and total frame sample times. Coordinates and translations are unscaled arbitrary SfM units; COLMAP image poses are world-to-camera quaternion and translation. Keep all run data private.

Textured views with translational parallax are required. Rotation-only footage, blur, repeated/poor texture, rolling shutter, or exposure changes can prevent registration. The synthetic textured-parallax acceptance fixture must register multiple frames; actual user footage is explicitly not run in this ticket.

## Final walk capture protocol

- Wear a stable camera aimed wide/rearward; lock the same 1x physical lens and orientation throughout. Avoid switching lenses or digital zoom.
- Obtain consent, avoid identifiable people/private screens, and redact sensitive imagery before sharing any derived data. Keep original video and all outputs local/private.
- Prefer textured, well-lit fixed surfaces. Walk smoothly with deliberate lateral/forward parallax; do not merely rotate in place. Leave fixed scene anchors visible across views.
- Record a same-scene repeated loop, plus one deliberately controlled object change; keep the rest of the scene stationary and note what changed.
- Include a visible known-length scale reference. Independently tape and record three distinct check lengths, at least one longer than 5 m; do not use checks to fit the reconstruction. Log marker identities, measured lengths, and endpoints.
- Log start/end points, route, timestamps, lens/settings, scale-reference placement, check endpoints, and the controlled change. Keep this log free of private imagery and credentials.
