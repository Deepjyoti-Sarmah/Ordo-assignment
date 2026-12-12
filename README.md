# Spatial data from a worn camera

Ordo take-home. This pipeline turns walks from a body-worn camera into a coloured 3D map, a floor-aligned top-down plan, a deduplicated object inventory whose entries link back to blurred source frames, and a report of what changed between two walks. Each stage writes its own measurements and its own failure reasons. A result that fails a check is reported as failing.

- **Write-up (Part H):** [docs/submission/writeup.md](docs/submission/writeup.md)
- **Datasets used:** Ordo's three supermarket walks (private, not in this repo), the Stray Scanner LiDAR sample, Bonn RGB-D Dynamic (two walks of one room plus a laser scan), and LaMAR HoloLens 2 sessions.

## Setup

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/). The viewer also needs Node 20 or later. CPU only; no GPU needed.

```sh
uv sync --locked --python 3.13                  # core pipeline and checks
uv sync --locked --python 3.13 --group detect   # adds YOLO for `ordo objects`
uv sync --locked --python 3.13 --extra depth    # adds Depth Anything for `ordo depth`
```

Checks: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run python -m unittest discover -s tests`, `uv run python -m unittest discover -s dataset -p 'test_*.py'`. The tests build their own tiny fixtures and download nothing.

## Commands

All commands run as `uv run --locked python -m ordo <command>`. Outputs go wherever `--output` points; keep them out of Git.

| Command | Input | Output |
|---|---|---|
| `map` | a capture in Stray Scanner layout (RGB video, depth PNGs, poses, intrinsics) | `cloud.ply`, `topdown.png`, `trajectory.csv`, `ledger.json` (per-frame pose and pairing evidence), `report.json` (floor fit, coverage, timings) |
| `sfm` | Ordo's fisheye videos (mono or side-by-side stereo) | one joint SfM model; per walk the same files as `map`, plus person-blurred frames |
| `objects` | a capture, or an `sfm` walk with `--walk` | `inventory.json` and blurred evidence crops for each object instance |
| `change` | two `map` outputs, optionally with their inventories and captures | `change_report.json` and `change_report.md` (registration residuals, and each change marked added, missing, moved, transient or not observed) |
| `reconstruct` | the Stray Scanner sample | three-view cloud plus the cross-view consistency gate |
| `convert-bonn` | a Bonn RGB-D sequence (TUM format) | a capture `map` can read |
| `convert-lamar` | a LaMAR HoloLens session | a capture `map` can read |
| `convert-multiscan` | a MultiScan Android export | a capture `map` can read |
| `depth` | a capture without depth | estimated depth, scale-fitted to the poses |

`--help` on any command lists its options.

## Reproduce the results

**LiDAR sample (Parts B, D, E).** Download and verify the sample as described in [docs/first-reconstruction.md](docs/first-reconstruction.md), then:

```sh
uv run --locked python -m ordo map --capture data/external/stray-scanner/8653a2142b --output out/sample/map
uv run --locked python -m ordo objects --capture data/external/stray-scanner/8653a2142b --output out/sample/objects
```

**Accuracy against a laser scan (Part C).** Commands and results are in [docs/validation/bonn-run.md](docs/validation/bonn-run.md). That page covers converting both Bonn walks, mapping them and comparing each map with the Leica scan.

**Change between two walks (Part F).**

```sh
uv run --locked python -m ordo change \
  --walk1 out/bonn/before/map --walk2 out/bonn/after/map \
  --capture1 out/bonn/before/converted --capture2 out/bonn/after/converted \
  --common-frame --output out/bonn/change
```

Thresholds are fixed in code. The noise threshold comes from a static control, re-measured before the final Bonn run. The method itself was redesigned after the first Bonn result, so Bonn is not a blind test. The full sequence is in [docs/validation/change.md](docs/validation/change.md).

**Head-worn walk (LaMAR).** See [docs/capture/lamar.md](docs/capture/lamar.md).

**Ordo supermarket walks (Part A).** The videos are private, so place them under `data/raw/ordo/` yourself. Then build one joint fisheye SfM model of all three walks. On a 12-thread laptop CPU this takes about 5 hours, most of it mapping:

```sh
uv run --locked python -m ordo sfm \
  --video data/raw/ordo/Mono.mp4        --layout mono --name mono \
  --video "data/raw/ordo/Stereo GS.mp4" --layout sbs  --name stereo_gs \
  --video "data/raw/ordo/Stereo RS.mp4" --layout sbs  --name stereo_rs \
  --vocab-tree data/external/models/vocab_tree_faiss_flickr100K_words32K.bin \
  --person-model data/external/models/yolox_s.onnx \
  --write-blurred-frames --output out/ordo
uv run --locked python -m ordo objects --walk out/ordo/mono --output out/ordo/objects-mono \
  --vocabulary store --image-size 640 --stride 2 --min-score 0.3
```

Each walk directory gets the same files as `map`, in SfM units with +Z up and the floor at z = 0. Scale stays unknown until the stereo baseline is passed with `--baseline-m`. Model sources, hashes and full results are in [docs/capture/ordo-walk-sfm.md](docs/capture/ordo-walk-sfm.md).

## Viewer

```sh
cd viewer && npm ci && npm run dev
```

Open the printed local URL. Choose a `cloud.ply` from a `map` output. Optionally add its `scene.json` (walk path) or an `inventory.json` from `ordo objects`. Click an object to see its class, position and blurred evidence frames. The viewer runs entirely in the browser and uploads nothing. See [viewer/README.md](viewer/README.md).

## Dataset

[dataset/](dataset/) holds the JSON schema for scene exports, a loader (`dataset/scene.py`) and a verifier (`dataset/verify.py`). What a scene contains, how it was made, its known errors and its privacy handling: [docs/submission/datasheet.md](docs/submission/datasheet.md).

## Privacy

Raw recordings, including Ordo's footage, never enter Git, issues, logs or CI. `ordo objects` blurs every detected person in memory before any image is written. Two person detectors run, and a person found by either is blurred. Evidence frames and crops are always blurred, and `ordo objects` colours `context.ply` from the blurred frames. `ordo map` blurs people before colouring `cloud.ply` only when run with `--blur-people` (needs the `detect` group). Use that flag for any walk that will be shared. Geometry is identical with or without it. Details: [docs/validation/redacted-evidence.md](docs/validation/redacted-evidence.md).

## How this was built

I wrote the specs and reviewed the work. Coding agents implemented tickets in parallel git worktrees, and every merge into the integration branch was re-checked (lint, strict types, full tests) before it landed. The process is in [docs/agents/workflow.md](docs/agents/workflow.md) and the history in [docs/agents/WORK_LOG.md](docs/agents/WORK_LOG.md). `python3 scripts/agents.py orchestrate` starts an agent session; it needs Pi 1.9.1 or later with an authenticated provider, and the `gh` CLI.
