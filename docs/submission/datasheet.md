# Dataset datasheet — handoff status

**Status: sample scaffold only; not the final assignment dataset.** This page describes the committed `dataset/example/scene.json`, a synthetic loader fixture. It contains a two-point illustrative path and no objects, capture imagery, or measured coordinates. The numeric path is fixture data, not a metric observation. No real or redacted media is committed.

## Format and intended use

Version 1 is a local JSON scene manifest for a viewer: required `version` (1), `title`, and `up_axis` (`y` or `z`); optional `path_m` and `objects`. Positions and paths are three-number coordinates nominally in metres. Objects carry stable IDs/labels, positions, and evidence records keyed by integer source `frame_id`; captions and relative image paths are optional. Additional metadata is permitted. Do not duplicate geometry/map data in metadata. See `dataset/schema/scene-v1.schema.json` and `dataset/scene.py`.

The stdlib loader validates core shape and finite coordinates, returns frozen typed records, and rejects absolute/traversal evidence image paths. It does not open images, verify that referenced files exist, apply JSON Schema, authenticate provenance, or establish units/accuracy. Schema and loader contracts are intentionally minimal and not a substitute for domain validation.

## Provenance, limitations, and release gate

No real capture, poses, intrinsics, calibration, uncertainty, independently validated metric source, or reconstruction result is present. **Scale checks: unavailable/not run. Revisit evidence: unavailable/not provided.** No object/change claims are made. Required evidence for any claimed object is an auditable source frame ID and, when released, a redacted local image path/caption. Missing evidence must be explicitly recorded as unavailable; never replace it with a guessed ID or invented observation. Distinguish sample from final, synthetic from real, and a metric source from independent metric validation.

Before calling a handoff final: record authorized source/revision and checksum; derive coordinates with stated units, axes, and method; validate scale independently; include per-claim frame evidence and required redacted assets; run schema/loader and viewer checks; inspect paths for traversal and confirm assets resolve; document unavailable checks/results. Privacy gate: obtain authorization, redact identifying media, review exports and metadata for faces/PII/location/credentials, and ensure raw media stays out of Git and artifacts. None of these final gates is claimed complete here.
