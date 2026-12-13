# Spatial data from a worn camera

Ordo take-home. This pipeline turns walks from a body-worn camera into a coloured 3D map, a floor-aligned top-down plan, a deduplicated object inventory whose entries link back to blurred source frames, and a report of what changed between two walks. Each stage writes its own measurements and its own failure reasons, and a result that fails a check is reported as failing.

- **Write-up (Part H):** [docs/submission/writeup.md](docs/submission/writeup.md)
- **Recording script:** [docs/submission/walkthrough.md](docs/submission/walkthrough.md)
- **Datasheet:** [docs/submission/datasheet.md](docs/submission/datasheet.md)

## What it does

```mermaid
flowchart LR
  subgraph Inputs
    O[Ordo walks<br/>fisheye mono + stereo]
    L[iPhone LiDAR<br/>Stray Scanner]
    B[Bonn RGB-D<br/>mocap + laser]
    H[LaMAR HoloLens 2]
  end
  O --> SFM[ordo sfm]
  L --> MAP[ordo map]
  B --> CB[convert-bonn] --> MAP
  H --> CL[convert-lamar] --> MAP
  SFM --> W[(walk output)]
  MAP --> W
  W --> OBJ[ordo objects] --> INV[(inventory.json<br/>+ blurred evidence)]
  W --> CH[ordo change]
  INV --> CH --> REP[(change_report)]
  W --> DS[dataset verify]
  W --> VW[viewer]
  INV --> VW
```

Every input ends in the same **walk output**, so the later stages are written once:

| File | Holds |
|---|---|
| `ledger.json` | per-frame camera pose, intrinsics, and the declared frame and units (for example "+Z up, floor z = 0, units sfm") |
| `cloud.ply` | coloured points in that frame |
| `trajectory.csv`, `scene.json` | the camera path, for the viewer and the dataset |
| `topdown.png` | floor-aligned plan (`map` only) |
| `report.json` | floor fit, coverage, timings and failure reasons |

## How it works

**Why one joint model.** To place a frame in 3D you need its pose, the geometry it sees, a frame shared with other walks, and a metric scale. Ordo's video has no IMU, calibration or depth, so `ordo sfm` recovers poses and geometry from the images with fisheye COLMAP. All three walks go into one model, because registering separate models to each other failed (fitness 0.06).

**Objects.** Each detection is lifted into 3D through its frame's pose, merged across frames, and touching shelf sections in a straight line become one shelf run, so one physical shelf is one instance:

```mermaid
flowchart LR
  F[blurred frame] --> Det[open-vocab detector<br/>store words] --> L[lift to 3D<br/>pose + geometry]
  L --> Mg{same class<br/>within 0.5 m?}
  Mg -->|yes, not in one frame| One[one instance]
  Mg -->|seen once| Drop[dropped]
  One --> R{shelf sections<br/>in a straight line?}
  R -->|yes| Run[one shelf run]
  R -->|no| Inv[(inventory.json<br/>+ evidence frames)]
  Run --> Inv
```

**Change.** Walks in one frame can be compared directly. Shelving doesn't move, so its disagreement between walks measures the noise floor, and a movable object counts as moved only above three times that:

```mermaid
sequenceDiagram
  participant W1 as Walk 1
  participant W2 as Walk 2
  participant C as ordo change
  W1->>C: cloud, inventory, poses
  W2->>C: cloud, inventory, poses
  C->>C: check the shared frame (held-out residuals)
  C->>C: voxel diff, people marked transient
  C->>C: match shelving anchors, measure noise
  C->>C: movable object moved only if > 3 × noise
  C-->>W1: change_report.json (added, missing, moved, not observed)
```

**Scaling to 1,000 hours a week** (write-up section 3). The device sends only keyframes, poses and blurred images; sites accumulate a pose graph and a running inventory:

```mermaid
flowchart LR
  subgraph Device
    V[VIO poses] --> K[keyframes ~2 fps<br/>while moving] --> B[blur people<br/>before writing] --> Q[quality log]
  end
  subgraph Cloud per session
    Fu[dense fusion] --> De[detection] --> Dr[drift report]
  end
  subgraph Per site
    PR[place recognition] --> PG[cross-session pose graph] --> Inv[running inventory + change]
  end
  Q --> Fu
  Dr --> PR
  Inv --> E[weekly dataset export<br/>+ human review]
```

## Results

Full methods and tables are in `docs/validation/`.

| Part | Result | Doc |
|---|---|---|
| Reconstruction | Ordo joint SfM: 2,173 of 2,173 frames, 1.17 px; global-shutter cloud 3.56 M points | [ordo-walk-sfm](docs/capture/ordo-walk-sfm.md) |
| Scale | ESTIMATED 1.78 m per map unit, 95% 1.54–2.05 (no baseline from Ordo) | [scale](docs/validation/scale.md) |
| Accuracy | Bonn cloud vs laser: 1.68 cm median, 5.66 cm p90 (passes 3 / 8 cm) | [bonn-run](docs/validation/bonn-run.md) |
| Distances | five map-vs-laser distances, two over 5 m: −2.1 and −7.6 cm | [bonn-distances](docs/validation/bonn-distances.md) |
| Drift | RGB-D odometry without loop closure vs mocap: 1.22 m off after 2.7 m | [drift](docs/validation/drift.md) |
| Hardware | blur tracks turning; rolling-shutter skew 3.5–6.7 ms; one-frame offset costs 2.2 cm | [hardware](docs/validation/hardware.md) |
| Objects | Ordo mono: 38 objects in 6 classes at confidence ≥ 0.25 | [objects](docs/objects.md) |
| Change | Bonn box found but below noise; no change claimed on Ordo | [change](docs/validation/change.md) |

## Setup

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/) and ffmpeg (`ffprobe` on the PATH). The viewer also needs Node 20 or later. CPU only; no GPU needed.

```sh
uv sync --locked --python 3.13                  # core pipeline and checks
uv sync --locked --python 3.13 --group detect   # adds YOLO for `ordo objects` and person blur
uv sync --locked --python 3.13 --extra depth    # adds Depth Anything for `ordo depth`
```

Checks (the same ones CI runs):

```sh
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pyright
uv run --locked python -m unittest discover -s tests
uv run --locked python -m unittest discover -s dataset -p 'test_*.py'
```

The tests build their own small fixtures and download nothing.

## Commands

All commands run as `uv run --locked python -m ordo <command>`. Outputs go wherever `--output` points; keep them out of Git. `--help` on any command lists its options.

| Command | Input | Output |
|---|---|---|
| `map` | a capture in Stray Scanner layout (RGB video, depth PNGs, poses, intrinsics) | walk output plus `topdown.png` |
| `sfm` | Ordo's fisheye videos (mono or side-by-side stereo) | one joint SfM model; per walk the walk output, plus person-blurred frames |
| `objects` | a capture, or an `sfm` walk with `--walk` | `inventory.json`, `report.json` and blurred evidence frames |
| `change` | two walk outputs, optionally with inventories and captures | `change_report.json` and `change_report.md` |
| `reconstruct` | the Stray Scanner sample | three-view cloud plus the cross-view consistency gate |
| `convert-bonn` | a Bonn RGB-D sequence (TUM format) | a capture `map` can read |
| `convert-lamar` | a LaMAR HoloLens session | a capture `map` can read |
| `convert-multiscan` | a MultiScan Android export | a capture `map` can read |
| `depth` | a capture without depth | estimated depth, scale-fitted to the poses |

## Reproduce the results

A full Ordo run, in order:

```mermaid
sequenceDiagram
  participant U as You
  participant S as ordo sfm
  participant O as ordo objects
  participant C as ordo change
  participant V as viewer
  U->>S: three videos in data/raw/ordo/
  S->>S: sample 3 Hz, blur people, joint fisheye COLMAP (~5 h)
  S-->>U: out/ordo/{mono,stereo_gs,stereo_rs,joint}/
  U->>O: --walk out/ordo/mono (per walk, 8–15 min)
  O-->>U: inventory.json + blurred frames
  U->>C: two walks + their inventories, --common-frame --scale-unknown
  C-->>U: change_report.json / .md
  U->>V: cloud.ply + inventory.json in the browser
```

**Ordo supermarket walks (Parts A, B, E).** The videos are private, so place them under `data/raw/ordo/` yourself. The joint model takes about 5 hours on a 12-thread laptop CPU, most of it mapping:

```sh
uv run --locked python -m ordo sfm \
  --video data/raw/ordo/Mono.mp4        --layout mono --name mono \
  --video "data/raw/ordo/Stereo GS.mp4" --layout sbs  --name stereo_gs \
  --video "data/raw/ordo/Stereo RS.mp4" --layout sbs  --name stereo_rs \
  --vocab-tree data/external/models/vocab_tree_faiss_flickr100K_words32K.bin \
  --person-model data/external/models/yolox_s.onnx \
  --write-blurred-frames --output out/ordo

for w in mono stereo_gs stereo_rs; do
  uv run --locked --group detect python -m ordo objects --walk out/ordo/$w \
    --output out/ordo/objects-$w --vocabulary store --image-size 640 --stride 2 --min-score 0.1
done
```

Each walk directory is in SfM units with +Z up and the floor at z = 0. Pass the stereo baseline with `--baseline-m` to make it metric; without it, `scripts/benchmark/scale_priors.py` gives the estimated scale. Model sources and hashes are in [docs/capture/ordo-walk-sfm.md](docs/capture/ordo-walk-sfm.md).

**Change between Ordo walks (Part F).** The walks share one frame, so registration is skipped and checked instead:

```sh
uv run --locked python -m ordo change \
  --walk1 out/ordo/mono --walk2 out/ordo/stereo_gs \
  --objects1 out/ordo/objects-mono --objects2 out/ordo/objects-stereo_gs \
  --common-frame --scale-unknown --output out/ordo/change-mono-gs
```

**LiDAR sample (Parts B, E).** Download and verify the sample as described in [docs/first-reconstruction.md](docs/first-reconstruction.md), then:

```sh
uv run --locked python -m ordo map --capture data/external/stray-scanner/8653a2142b --output out/sample/map
uv run --locked python -m ordo objects --capture data/external/stray-scanner/8653a2142b --output out/sample/objects
```

**Accuracy, distances and drift on Bonn (Part C).** Converting and mapping both Bonn walks and comparing with the laser scan is in [docs/validation/bonn-run.md](docs/validation/bonn-run.md). Then:

```sh
uv run --locked python -m scripts.benchmark.bonn_distances --laser-xyz LASER.xyz \
  --before-map out/bonn/before/map --after-map out/bonn/after/map \
  --features scripts/benchmark/bonn_distance_features.json --output out/bonn/distances
uv run --locked python -m scripts.benchmark.bonn_drift SEQUENCE_DIR --output out/bonn/drift
```

**Change on Bonn (Part F).**

```sh
uv run --locked python -m ordo change \
  --walk1 out/bonn/before/map --walk2 out/bonn/after/map \
  --capture1 out/bonn/before/converted --capture2 out/bonn/after/converted \
  --common-frame --output out/bonn/change
```

Thresholds are fixed in code. The method was redesigned after the first Bonn result, so Bonn is not a blind test; the sequence is in [docs/validation/change.md](docs/validation/change.md).

**Hardware evidence and scale (Parts D, B).**

```sh
uv run --locked python -m scripts.benchmark.hardware_evidence --run out/ordo --videos data/raw/ordo --output out/ordo/hardware
uv run --locked python -m scripts.benchmark.scale_priors --run out/ordo --objects-root out/ordo --output out/ordo/scale
uv run --locked python -m scripts.benchmark.floor_tiles --run out/ordo --output out/ordo/floor-tiles
```

**Head-worn walk (LaMAR).** See [docs/capture/lamar.md](docs/capture/lamar.md).

## Viewer

```sh
cd viewer && npm ci && npm run dev
```

Open the printed local URL and choose a `cloud.ply` from a walk output. Optionally add its `scene.json` (walk path) or an `inventory.json` from `ordo objects`, plus that run's `frames/`. Click an object to see its class, position and blurred evidence frames. The viewer runs in the browser and uploads nothing. See [viewer/README.md](viewer/README.md).

## Dataset

[dataset/](dataset/) holds the JSON schema for scene exports, a loader (`dataset/scene.py`) and a verifier (`dataset/verify.py`). The verifier rejects a walk whose files declare contradictory units. What a scene contains, how it was made, its known errors and its privacy handling are in [docs/submission/datasheet.md](docs/submission/datasheet.md).

## Privacy

Raw recordings, including Ordo's footage, never enter Git, issues, logs or CI. `ordo sfm` blurs people in the frames it writes. `ordo objects` blurs every detected person in memory before any image is written; two person detectors run, and a person found by either is blurred. `ordo map` blurs people before colouring `cloud.ply` only with `--blur-people` (needs the `detect` group), so use that flag for any walk that will be shared. Details: [docs/validation/redacted-evidence.md](docs/validation/redacted-evidence.md).

## How this was built

I wrote the specs and reviewed the work. Coding agents (Claude, and Codex through the Pi runner in Herdr terminals) implemented tickets in parallel git worktrees. Pi tickets got an independent review with a PASS or FAIL verdict, and every merge was re-checked with lint, strict types and the full tests before it landed:

```mermaid
sequenceDiagram
  participant Me as Orchestrator
  participant A as Agent (own worktree)
  participant R as Reviewer
  participant I as Integration branch
  Me->>A: ticket spec + data paths
  A->>A: implement, test, run on real data
  A->>R: candidate commit
  R-->>Me: VERDICT PASS / FAIL + findings
  Me->>I: merge one branch at a time
  I->>I: ruff, pyright strict, all tests (pipefail)
  Me->>Me: docs say what is verified and what isn't
```

The process is in [docs/agents/workflow.md](docs/agents/workflow.md) and the history in [docs/agents/WORK_LOG.md](docs/agents/WORK_LOG.md). `python3 scripts/agents.py orchestrate` starts an agent session; it needs Pi 1.9.1 or later with an authenticated provider, and the `gh` CLI.
