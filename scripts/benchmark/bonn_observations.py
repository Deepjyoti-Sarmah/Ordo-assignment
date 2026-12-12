#!/usr/bin/env python3
"""Build a metadata-only observation ledger from an extracted TUM sequence.

This records timestamp associations and declared asset availability only. It does
not validate synchronization, decode pixels, or interpret marker poses as camera poses.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Sequence


class LedgerError(ValueError):
    """Invalid sequence metadata with actionable source context."""


@dataclass(frozen=True, slots=True)
class Entry:
    timestamp: str
    path: str
    available: bool


@dataclass(frozen=True, slots=True)
class Pose:
    timestamp: str
    tx: str
    ty: str
    tz: str
    qx: str
    qy: str
    qz: str
    qw: str


def timestamp(token: str, source: Path, line: int) -> Decimal:
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise LedgerError(f"{source}:{line}: invalid timestamp {token!r}") from exc
    if not value.is_finite():
        raise LedgerError(f"{source}:{line}: timestamp must be finite: {token!r}")
    return value


def safe_asset(token: str, source: Path, line: int) -> str:
    # TUM lists use POSIX relative paths; reject platform-independent traversal,
    # absolute paths, and Windows drive/UNC spellings before touching the filesystem.
    normalized = token.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (not token or path.is_absolute() or re.match(r"^[A-Za-z]:", normalized)
            or any(part in ("", ".", "..") for part in normalized.split("/"))):
        raise LedgerError(f"{source}:{line}: asset path must be a safe relative path: {token!r}")
    return normalized


def read_assets(list_file: Path, root: Path) -> list[Entry]:
    entries: list[Entry] = []
    seen: set[Decimal] = set()
    try:
        lines = list_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise LedgerError(f"cannot read {list_file}: {exc}") from exc
    for number, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) != 2:
            raise LedgerError(f"{list_file}:{number}: expected timestamp and relative asset path")
        stamp = timestamp(fields[0], list_file, number)
        if stamp in seen:
            raise LedgerError(f"{list_file}:{number}: duplicate timestamp {fields[0]!r}")
        seen.add(stamp)
        rel = safe_asset(fields[1], list_file, number)
        candidate = root.joinpath(*rel.split("/"))
        # Symlinks must not escape the selected extracted sequence either.
        try:
            candidate.resolve(strict=False).relative_to(root.resolve())
        except ValueError as exc:
            raise LedgerError(f"{list_file}:{number}: asset resolves outside sequence root: {rel!r}") from exc
        entries.append(Entry(str(stamp), rel, candidate.is_file()))
    return entries


def read_poses(list_file: Path) -> list[Pose]:
    poses: list[Pose] = []
    seen: set[Decimal] = set()
    try:
        lines = list_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise LedgerError(f"cannot read {list_file}: {exc}") from exc
    for number, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) != 8:
            raise LedgerError(f"{list_file}:{number}: expected timestamp tx ty tz qx qy qz qw")
        stamp = timestamp(fields[0], list_file, number)
        try:
            values = [Decimal(part) for part in fields[1:]]
        except InvalidOperation as exc:
            raise LedgerError(f"{list_file}:{number}: pose contains a non-number") from exc
        if not all(value.is_finite() for value in values):
            raise LedgerError(f"{list_file}:{number}: pose values must be finite")
        if stamp in seen:
            raise LedgerError(f"{list_file}:{number}: duplicate pose timestamp {fields[0]!r}")
        seen.add(stamp)
        poses.append(Pose(str(stamp), *(str(value) for value in values)))
    return poses


def associate(rgb: Sequence[Entry], depth: Sequence[Entry], deadline: Decimal) -> list[dict[str, object]]:
    """Greedy chronological nearest pairing; ties and reused depth timestamps fail.

    Each RGB chooses the closest still-unused depth within the inclusive deadline.
    Equal-distance candidates are rejected, as is a later choice that would make
    the one-to-one result dependent on arbitrary list ordering.
    """
    available = set(range(len(depth)))
    used: set[int] = set()
    result: list[dict[str, object]] = []
    for rgb_index, frame in enumerate(rgb):
        stamp = Decimal(frame.timestamp)
        candidates = [(abs(stamp - Decimal(depth[i].timestamp)), i) for i in available
                      if abs(stamp - Decimal(depth[i].timestamp)) <= deadline]
        candidates.sort()
        if candidates and len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
            raise LedgerError(f"ambiguous RGB timestamp {frame.timestamp}: tied depth candidates")
        match: Entry | None = None
        delta: Decimal | None = None
        if candidates:
            delta, chosen = candidates[0]
            match = depth[chosen]
            available.remove(chosen)
            used.add(chosen)
        result.append({"rgb": asdict(frame), "depth": asdict(match) if match else None,
                       "delta_seconds": str(delta) if delta is not None else None,
                       "pose_timing": "independent; no pose-to-RGB/depth association asserted"})
    return result


def build_ledger(rgb_file: Path, depth_file: Path, groundtruth_file: Path,
                 *, deadline_seconds: Decimal) -> dict[str, object]:
    if not deadline_seconds.is_finite() or deadline_seconds < 0:
        raise LedgerError("deadline seconds must be a finite non-negative Decimal")
    root = rgb_file.parent.resolve()
    if depth_file.parent.resolve() != root or groundtruth_file.parent.resolve() != root:
        raise LedgerError("all timestamp lists must be in the same sequence root")
    rgb = read_assets(rgb_file, root)
    depth = read_assets(depth_file, root)
    poses = read_poses(groundtruth_file)
    pairs = associate(rgb, depth, deadline_seconds)
    matched_depth = {str(pair["depth"]["timestamp"]) for pair in pairs if pair["depth"] is not None}
    unmatched_depth = [asdict(entry) for entry in depth if entry.timestamp not in matched_depth]
    return {"format": "bonn-tum-observation-ledger-v1", "sequence_root": ".",
            "deadline_seconds": str(deadline_seconds), "association_policy":
            "RGB chronological input order; nearest unused depth within inclusive deadline; ties rejected",
            "pose_semantics": "groundtruth timestamps are recorded independently; quaternion order x y z w; not asserted to be camera poses",
            "rgb_count": len(rgb), "depth_count": len(depth), "pose_count": len(poses),
            "rgb_depth_associations": pairs,
            "unmatched_depth": unmatched_depth,
            "poses": [asdict(pose) for pose in poses]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True, help="local rgb.txt")
    parser.add_argument("--depth", type=Path, required=True, help="local depth.txt")
    parser.add_argument("--groundtruth", type=Path, required=True, help="local groundtruth.txt")
    parser.add_argument("--deadline-seconds", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        deadline = Decimal(args.deadline_seconds)
        ledger = build_ledger(args.rgb, args.depth, args.groundtruth, deadline_seconds=deadline)
        args.output.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (LedgerError, InvalidOperation, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
