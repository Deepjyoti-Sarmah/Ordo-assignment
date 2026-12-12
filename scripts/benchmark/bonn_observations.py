#!/usr/bin/env python3
"""Build a metadata-only observation ledger from an extracted TUM sequence.

This records timestamp associations and declared asset availability only. It does
not validate synchronization, decode pixels, or interpret marker poses as camera poses.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath

LEDGER_FORMAT = "bonn-tum-observation-ledger-v1"
ASSOCIATION_POLICY = (
    "RGB in listed order; nearest unused depth within inclusive deadline; ties rejected"
)
POSE_SEMANTICS = (
    "groundtruth timestamps are recorded independently; quaternion order x y z w; "
    "not asserted to be camera poses"
)


class LedgerError(ValueError):
    """Invalid sequence metadata with actionable source context."""


@dataclass(frozen=True, slots=True)
class Entry:
    """One RGB or depth list row; `path` is relative to the sequence root."""

    timestamp: str
    path: str
    available: bool


@dataclass(frozen=True, slots=True)
class Pose:
    """One groundtruth row, kept as written (decimal strings, quaternion x y z w)."""

    timestamp: str
    tx: str
    ty: str
    tz: str
    qx: str
    qy: str
    qz: str
    qw: str


@dataclass(frozen=True, slots=True)
class Association:
    """An RGB observation and its chosen depth, or `None` when nothing is within the deadline."""

    rgb: Entry
    depth: Entry | None
    delta_seconds: str | None


@dataclass(frozen=True, slots=True)
class Ledger:
    deadline_seconds: str
    rgb: tuple[Entry, ...]
    depth: tuple[Entry, ...]
    poses: tuple[Pose, ...]
    associations: tuple[Association, ...]

    @property
    def unmatched_depth(self) -> tuple[Entry, ...]:
        matched = {
            pair.depth.timestamp for pair in self.associations if pair.depth is not None
        }
        return tuple(entry for entry in self.depth if entry.timestamp not in matched)

    def to_json(self) -> dict[str, object]:
        return {
            "format": LEDGER_FORMAT,
            "sequence_root": ".",
            "deadline_seconds": self.deadline_seconds,
            "association_policy": ASSOCIATION_POLICY,
            "pose_semantics": POSE_SEMANTICS,
            "rgb_count": len(self.rgb),
            "depth_count": len(self.depth),
            "pose_count": len(self.poses),
            "rgb_depth_associations": [
                {
                    **asdict(pair),
                    "pose_timing": "independent; no pose-to-RGB/depth association asserted",
                }
                for pair in self.associations
            ],
            "unmatched_depth": [asdict(entry) for entry in self.unmatched_depth],
            "poses": [asdict(pose) for pose in self.poses],
        }


def _timestamp(token: str, source: Path, line: int) -> Decimal:
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise LedgerError(f"{source}:{line}: invalid timestamp {token!r}") from exc
    if not value.is_finite():
        raise LedgerError(f"{source}:{line}: timestamp must be finite: {token!r}")
    return value


def _safe_asset(token: str, source: Path, line: int) -> str:
    # TUM lists use POSIX relative paths; reject platform-independent traversal,
    # absolute paths, and Windows drive/UNC spellings before touching the filesystem.
    normalized = token.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not token
        or path.is_absolute()
        or re.match(r"^[A-Za-z]:", normalized)
        or any(part in ("", ".", "..") for part in normalized.split("/"))
    ):
        raise LedgerError(
            f"{source}:{line}: asset path must be a safe relative path: {token!r}"
        )
    return normalized


def _data_rows(list_file: Path) -> list[tuple[int, list[str]]]:
    try:
        lines = list_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise LedgerError(f"cannot read {list_file}: {exc}") from exc
    rows: list[tuple[int, list[str]]] = []
    for number, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            rows.append((number, stripped.split()))
    return rows


def read_assets(list_file: Path, root: Path) -> list[Entry]:
    """Parse an rgb.txt/depth.txt list; reject duplicates and paths escaping `root`."""
    entries: list[Entry] = []
    seen: set[Decimal] = set()
    resolved_root = root.resolve()
    for number, fields in _data_rows(list_file):
        if len(fields) != 2:
            raise LedgerError(
                f"{list_file}:{number}: expected timestamp and relative asset path"
            )
        stamp = _timestamp(fields[0], list_file, number)
        if stamp in seen:
            raise LedgerError(
                f"{list_file}:{number}: duplicate timestamp {fields[0]!r}"
            )
        seen.add(stamp)
        rel = _safe_asset(fields[1], list_file, number)
        candidate = root.joinpath(*rel.split("/"))
        # Symlinks must not escape the selected extracted sequence either.
        if not candidate.resolve(strict=False).is_relative_to(resolved_root):
            raise LedgerError(
                f"{list_file}:{number}: asset resolves outside sequence root: {rel!r}"
            )
        entries.append(Entry(str(stamp), rel, candidate.is_file()))
    return entries


def read_poses(list_file: Path) -> list[Pose]:
    """Parse groundtruth.txt rows `timestamp tx ty tz qx qy qz qw` without interpreting them."""
    poses: list[Pose] = []
    seen: set[Decimal] = set()
    for number, fields in _data_rows(list_file):
        if len(fields) != 8:
            raise LedgerError(
                f"{list_file}:{number}: expected timestamp tx ty tz qx qy qz qw"
            )
        stamp = _timestamp(fields[0], list_file, number)
        if stamp in seen:
            raise LedgerError(
                f"{list_file}:{number}: duplicate pose timestamp {fields[0]!r}"
            )
        seen.add(stamp)
        try:
            values = [Decimal(part) for part in fields[1:]]
        except InvalidOperation as exc:
            raise LedgerError(
                f"{list_file}:{number}: pose contains a non-number"
            ) from exc
        if not all(value.is_finite() for value in values):
            raise LedgerError(f"{list_file}:{number}: pose values must be finite")
        tx, ty, tz, qx, qy, qz, qw = (str(value) for value in values)
        poses.append(Pose(str(stamp), tx, ty, tz, qx, qy, qz, qw))
    return poses


def associate(
    rgb: Sequence[Entry], depth: Sequence[Entry], *, deadline: Decimal
) -> list[Association]:
    """Greedy one-to-one pairing in RGB list order.

    Each RGB takes the closest still-unused depth with |delta| <= `deadline` seconds.
    An equal-distance tie among in-deadline candidates raises `LedgerError`. The result
    depends on RGB list order when two RGB frames compete for one depth frame; that is
    the declared policy, not a synchronization guarantee. Cost is O(len(rgb) * len(depth)).
    """
    unused = set(range(len(depth)))
    depth_stamps = [Decimal(entry.timestamp) for entry in depth]
    result: list[Association] = []
    for frame in rgb:
        stamp = Decimal(frame.timestamp)
        candidates = sorted(
            (abs(stamp - depth_stamps[i]), i)
            for i in unused
            if abs(stamp - depth_stamps[i]) <= deadline
        )
        if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
            raise LedgerError(
                f"ambiguous RGB timestamp {frame.timestamp}: tied depth candidates"
            )
        if not candidates:
            result.append(Association(frame, None, None))
            continue
        delta, chosen = candidates[0]
        unused.remove(chosen)
        result.append(Association(frame, depth[chosen], str(delta)))
    return result


def build_ledger(
    rgb_file: Path,
    depth_file: Path,
    groundtruth_file: Path,
    *,
    deadline_seconds: Decimal,
) -> Ledger:
    """Read the three TUM lists (which must share one directory, the sequence root)."""
    if not deadline_seconds.is_finite() or deadline_seconds < 0:
        raise LedgerError("deadline seconds must be a finite non-negative Decimal")
    root = rgb_file.parent.resolve()
    if depth_file.parent.resolve() != root or groundtruth_file.parent.resolve() != root:
        raise LedgerError("all timestamp lists must be in the same sequence root")
    rgb = read_assets(rgb_file, root)
    depth = read_assets(depth_file, root)
    poses = read_poses(groundtruth_file)
    pairs = associate(rgb, depth, deadline=deadline_seconds)
    return Ledger(
        str(deadline_seconds), tuple(rgb), tuple(depth), tuple(poses), tuple(pairs)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True, help="local rgb.txt")
    parser.add_argument("--depth", type=Path, required=True, help="local depth.txt")
    parser.add_argument(
        "--groundtruth", type=Path, required=True, help="local groundtruth.txt"
    )
    parser.add_argument("--deadline-seconds", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        deadline = Decimal(args.deadline_seconds)
        ledger = build_ledger(
            args.rgb, args.depth, args.groundtruth, deadline_seconds=deadline
        )
        args.output.write_text(
            json.dumps(ledger.to_json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (LedgerError, InvalidOperation, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
