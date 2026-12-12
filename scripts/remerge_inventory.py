#!/usr/bin/env python3
"""Apply the shelving-run merge and duplicate audit to an existing inventory.

Re-running the detector is CPU heavy; this reads a finished ``inventory.json``
(as written by ``ordo objects``), joins its structural objects with
``ordo.shelving.shelving_run_groups`` on their stored ``aabb_m`` boxes and
``position_m`` centroids, and
writes a new ``inventory.json`` and ``duplicate_audit.json`` to an empty
output directory. No image is copied: ``evidence[].image`` and ``thumbnail``
stay relative to the source inventory's directory, recorded as
``inventory.shelving_remerge.evidence_root``.

Run from the repository root::

    uv run --locked python -m scripts.remerge_inventory \\
        OBJECTS_DIR/inventory.json --output OUT_DIR [--trajectory WALK/trajectory.csv]

Tolerances are ``RunTolerances.nominal`` (0.25 m gap, 0.5 m thickness) in a
metric inventory. For a scale-unknown walk in a floor-aligned frame (floor at
up = 0) they are converted by assuming the median camera height (from
``--trajectory``, else the inventory's ``path_m``) is 1.4 m;
``--units-per-metre`` overrides both.

Differences from merging inside ``ordo objects``: stored boxes are already the
median of per-view bounds and only supported objects survive, so unsupported
single-view sections cannot bridge two supported ones here.
"""

import argparse
import csv
import json
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ordo.capture import FrameId
from ordo.objects import Vector3, suspected_duplicates
from ordo.shelving import (
    NOMINAL_CAMERA_HEIGHT_M,
    Bounds,
    RunTolerances,
    UpAxis,
    audit_duplicates,
    shelving_run_groups,
    union_bounds,
    units_per_metre_from_camera_heights,
)

type Json = dict[str, object]


class RemergeError(ValueError):
    """The inventory or its inputs do not satisfy the documented shape."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredObject:
    """One ``objects[]`` row, validated; ``row`` is the decoded JSON (not copied)."""

    label: str
    centroid_m: Vector3
    aabb_m: Bounds
    frame_ids: tuple[FrameId, ...]
    row: Json


@dataclass(frozen=True, slots=True, kw_only=True)
class ScaleRule:
    """Inventory length units per nominal metre, and how that was chosen."""

    units_per_metre: float
    rule: str

    @property
    def tolerances(self) -> RunTolerances:
        return RunTolerances.nominal(units_per_metre=self.units_per_metre)


def read_objects(inventory: Json) -> list[StoredObject]:
    """Validate ``objects[]``: id, label, position_m, aabb_m and evidence frames."""
    rows = inventory.get("objects")
    if not isinstance(rows, list):
        raise RemergeError("inventory has no objects list")
    objects: list[StoredObject] = []
    for index, row in enumerate(cast(list[object], rows)):
        where = f"objects[{index}]"
        if not isinstance(row, dict):
            raise RemergeError(f"{where}: not an object")
        row = cast(Json, row)
        label, identifier = row.get("label"), row.get("id")
        if not isinstance(label, str) or not isinstance(identifier, str):
            raise RemergeError(f"{where}: id and label must be strings")
        aabb = _dict(row.get("aabb_m"), f"{where}.aabb_m")
        low = _vector(aabb.get("min_m"), f"{where}.aabb_m.min_m")
        high = _vector(aabb.get("max_m"), f"{where}.aabb_m.max_m")
        if any(a > b for a, b in zip(low, high, strict=True)):
            raise RemergeError(f"{where}: aabb_m min exceeds max")
        objects.append(
            StoredObject(
                label=label,
                centroid_m=_vector(row.get("position_m"), f"{where}.position_m"),
                aabb_m=(low, high),
                frame_ids=tuple(
                    sorted({f"{frame:06d}" for frame in _evidence_frames(row, where)})
                ),
                row=row,
            )
        )
    return objects


def scale_rule(
    inventory: Json, *, camera_heights: Sequence[float] | None, up_axis: UpAxis
) -> ScaleRule:
    """1 for metres; else a nominal 1.4 m median camera height above floor 0."""
    if inventory.get("units") == "metres":
        return ScaleRule(units_per_metre=1.0, rule="metric inventory")
    capture = _dict(inventory.get("capture"), "capture")
    frame = capture.get("coordinate_frame")
    if not isinstance(frame, str) or not re.search(rf"floor {up_axis} = 0\b", frame):
        raise RemergeError(
            "scale-unknown inventory is not floor-aligned; pass --units-per-metre"
        )
    source = "trajectory"
    if camera_heights is None:
        source = "inventory path_m"
        path = inventory.get("path_m")
        if not isinstance(path, list):
            raise RemergeError("no path_m camera positions; pass --trajectory")
        axis = 2 if up_axis == "z" else 1
        camera_heights = [
            _vector(p, "path_m[]")[axis] for p in cast(list[object], path)
        ]
    if not camera_heights:
        raise RemergeError("no camera heights")
    median = statistics.median(camera_heights)
    return ScaleRule(
        units_per_metre=units_per_metre_from_camera_heights(camera_heights),
        rule=f"median camera height {median:.4g} ({source}, {len(camera_heights)} "
        f"cameras) = nominal {NOMINAL_CAMERA_HEIGHT_M} m",
    )


def remerge(
    inventory: Json, *, rule: ScaleRule, evidence_root: str
) -> tuple[Json, Json]:
    """Return (new inventory, audit). Neither input nor its rows are mutated."""
    up_axis = _up_axis(inventory)
    meta = _dict(inventory.get("inventory"), "inventory")
    thresholds = _dict(meta.get("thresholds"), "inventory.thresholds")
    merge_distance = thresholds.get("merge_distance")
    if not isinstance(merge_distance, (int, float)) or not math.isfinite(
        merge_distance
    ):
        raise RemergeError("inventory.thresholds.merge_distance is not a number")
    before = read_objects(inventory)
    tolerances = rule.tolerances
    groups = shelving_run_groups(before, up_axis=up_axis, tolerances=tolerances)
    after = [_merged([before[i] for i in group]) for group in groups]
    ids = _ids([o.label for o in after])
    rows: list[Json] = []
    for identifier, group, merged in zip(ids, groups, after, strict=True):
        rows.append(
            {
                **merged.row,
                "id": identifier,
                "source_ids": [before[i].row["id"] for i in group],
            }
        )
    duplicates = suspected_duplicates(after, within_m=2 * merge_distance)
    audit_before = audit_duplicates(before, merge_distance=merge_distance)
    audit_after = audit_duplicates(after, merge_distance=merge_distance)
    provenance: Json = {
        "evidence_root": evidence_root,
        "note": "evidence[].image and thumbnail are relative to evidence_root; "
        "no image was copied. Runs keep the thumbnail of their best-scoring member.",
        "units_per_metre": rule.units_per_metre,
        "scale_rule": rule.rule,
        "max_gap": tolerances.max_gap,
        "max_thickness": tolerances.max_thickness,
        "objects_before": len(before),
        "objects_after": len(after),
    }
    new_inventory: Json = {
        **inventory,
        "objects": rows,
        "inventory": {
            **meta,
            "thresholds": {
                **thresholds,
                "shelving_max_gap": tolerances.max_gap,
                "shelving_max_thickness": tolerances.max_thickness,
            },
            "suspected_duplicates": [
                {
                    "ids": [ids[d.first], ids[d.second]],
                    "distance": round(d.distance_m, 3),
                    "co_visible": d.co_visible,
                }
                for d in duplicates
            ],
            "shelving_remerge": provenance,
        },
    }
    audit: Json = {
        **provenance,
        "merge_distance": merge_distance,
        "units": inventory.get("units"),
        "before": {
            "same_class_pairs_below_merge_distance": (
                audit_before.same_class_pairs_below_merge_distance
            ),
            "class_histogram": audit_before.class_histogram,
        },
        "after": {
            "same_class_pairs_below_merge_distance": (
                audit_after.same_class_pairs_below_merge_distance
            ),
            "class_histogram": audit_after.class_histogram,
            "suspected_duplicate_pairs": len(duplicates),
        },
        "runs": [
            {"id": row["id"], "source_ids": row["source_ids"]}
            for row in rows
            if len(cast(list[object], row["source_ids"])) > 1
        ],
    }
    return new_inventory, audit


def read_camera_heights(trajectory: Path, *, up_axis: UpAxis) -> list[float]:
    """Up coordinate of every camera in an ``ordo sfm`` trajectory.csv."""
    column = f"{up_axis}_sfm"
    with trajectory.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or column not in rows[0]:
        raise RemergeError(f"{trajectory}: no {column} column")
    return [float(row[column]) for row in rows]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Apply the shelving-run merge and duplicate audit to an inventory."
    )
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--units-per-metre", type=float)
    args = parser.parse_args(argv)
    source = cast(Path, args.inventory).resolve()
    output = cast(Path, args.output)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output}: output directory is not empty")
    decoded = cast(object, json.loads(source.read_text(encoding="utf-8")))
    inventory = _dict(decoded, str(source))
    up_axis = _up_axis(inventory)
    units_per_metre = cast(float | None, args.units_per_metre)
    trajectory = cast(Path | None, args.trajectory)
    if units_per_metre is not None:
        rule = ScaleRule(units_per_metre=units_per_metre, rule="--units-per-metre")
    else:
        heights = (
            None
            if trajectory is None
            else read_camera_heights(trajectory, up_axis=up_axis)
        )
        rule = scale_rule(inventory, camera_heights=heights, up_axis=up_axis)
    new_inventory, audit = remerge(
        inventory, rule=rule, evidence_root=str(source.parent)
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, document in (
        ("inventory.json", new_inventory),
        ("duplicate_audit.json", audit),
    ):
        (output / name).write_text(
            json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(
        json.dumps({k: audit[k] for k in ("scale_rule", "before", "after")}, indent=2)
    )


def _merged(members: list[StoredObject]) -> StoredObject:
    if len(members) == 1:
        return members[0]
    evidence = sorted(
        (
            cast(Json, item)
            for member in members
            for item in cast(list[object], member.row["evidence"])
        ),
        key=lambda item: cast(int, item["frame_id"]),
    )
    scores = [_number(item.get("score"), "evidence[].score") for item in evidence]
    best_index = max(range(len(evidence)), key=lambda i: scores[i])
    best = evidence[best_index]
    owner = next(
        m
        for m in members
        if any(e is best for e in cast(list[object], m.row["evidence"]))
    )
    low, high = union_bounds(m.aabb_m for m in members)
    centre = cast(Vector3, tuple((a + b) / 2 for a, b in zip(low, high, strict=True)))
    frame_ids = tuple(sorted({f for m in members for f in m.frame_ids}))
    row: Json = {
        "label": members[0].label,
        "position_m": [round(v, 4) for v in centre],
        "aabb_m": {
            "min_m": [round(v, 4) for v in low],
            "max_m": [round(v, 4) for v in high],
        },
        "views": len(frame_ids),
        "confidence": round(sum(scores) / len(scores), 4),
        "localization_spread_m": max(
            _number(m.row.get("localization_spread_m", 0.0), "spread") for m in members
        ),
        "support": "supported",
        "best_frame_id": best["frame_id"],
        "thumbnail": owner.row.get("thumbnail"),
        "thumbnail_sha256": owner.row.get("thumbnail_sha256"),
        "evidence": evidence,
    }
    return StoredObject(
        label=members[0].label,
        centroid_m=centre,
        aabb_m=(low, high),
        frame_ids=frame_ids,
        row=row,
    )


def _ids(labels: Sequence[str]) -> list[str]:
    counts: dict[str, int] = {}
    ids: list[str] = []
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        ids.append(f"{slug or 'object'}-{counts[label]:02d}")
    return ids


def _up_axis(inventory: Json) -> UpAxis:
    up = inventory.get("up_axis")
    if up == "y":
        return "y"
    if up == "z":
        return "z"
    raise RemergeError(f"up_axis must be 'y' or 'z', got {up!r}")


def _evidence_frames(row: Json, where: str) -> list[int]:
    evidence = row.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise RemergeError(f"{where}: evidence must be a nonempty list")
    frames: list[int] = []
    for item in cast(list[object], evidence):
        frame = _dict(item, f"{where}.evidence[]").get("frame_id")
        if not isinstance(frame, int) or frame < 0:
            raise RemergeError(f"{where}: evidence frame_id must be an integer >= 0")
        frames.append(frame)
    return frames


def _dict(value: object, where: str) -> Json:
    if not isinstance(value, dict):
        raise RemergeError(f"{where}: expected an object")
    return cast(Json, value)


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RemergeError(f"{where}: expected a number")
    if not math.isfinite(value):
        raise RemergeError(f"{where}: not finite")
    return float(value)


def _vector(value: object, where: str) -> Vector3:
    if not isinstance(value, list) or len(cast(list[object], value)) != 3:
        raise RemergeError(f"{where}: expected 3 numbers")
    x, y, z = (_number(v, where) for v in cast(list[object], value))
    return (x, y, z)


if __name__ == "__main__":
    main()
