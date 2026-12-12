#!/usr/bin/env python3
"""Release only explicitly approved reviewed derivatives; never infers human review."""
from __future__ import annotations

import argparse
import json
import hashlib
import hmac
import os
import re
import shutil
import tempfile
from pathlib import Path


EXPORT_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".ppm"})


def safe_file(root: Path, relative: str) -> Path:
    """Resolve a bound regular file and reject traversal and every symlink component."""
    candidate = Path(relative)
    if candidate.is_absolute() or not relative or any(part in (".", "..") for part in candidate.parts):
        raise ValueError(f"invalid relative asset reference: {relative!r}")
    current = root
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink asset reference rejected")
    resolved_root = root.resolve(strict=True)
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
        raise ValueError("asset is outside its bound root or not a file")
    return resolved


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def release(restricted: Path, reviewed: Path, export: Path, approval_path: Path) -> None:
    """Copy mapped reviewed files into a new export directory after explicit approvals."""
    roots = [path.resolve(strict=True) for path in (restricted, reviewed)]
    target = export.resolve(strict=False)
    if any(not path.is_dir() for path in roots):
        raise ValueError("input roots must be existing directories")
    if len(set(roots + [target])) != 3 or any(a == b or a in b.parents or b in a.parents for i, a in enumerate(roots + [target]) for b in (roots + [target])[i + 1:]):
        raise ValueError("restricted, reviewed, and export roots must be disjoint")
    approval = json.loads(approval_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(approval, dict) or not isinstance(approval.get("approvals"), list):
        raise ValueError("approval document must contain an approvals list")
    if not approval["approvals"]:
        raise ValueError("approval list must not be empty")
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_files: set[Path] = set()
    for item in approval["approvals"]:
        if not isinstance(item, dict) or set(item) != {"source_id", "derivative_id", "source", "derivative", "approved", "expected_sha256"}:
            raise ValueError("each mapping requires source_id, derivative_id, source, derivative, approved")
        source_id, derivative_id = item["source_id"], item["derivative_id"]
        expected_digest = item["expected_sha256"]
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
            raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
        if not all(isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", v) for v in (source_id, derivative_id)) or source_id in seen or derivative_id in seen:
            raise ValueError("ambiguous or invalid source/derivative ID")
        seen.update((source_id, derivative_id))
        if item["approved"] is not True:
            raise ValueError(f"derivative {derivative_id!r} lacks explicit human approval")
        source = safe_file(roots[0], item["source"])
        derivative = safe_file(roots[1], item["derivative"])
        if source in seen_files or derivative in seen_files:
            raise ValueError("ambiguous mapping: a source or derivative file is referenced more than once")
        seen_files.update((source, derivative))
        suffix = derivative.suffix.lower()
        if suffix not in EXPORT_SUFFIXES:
            raise ValueError(f"derivative {derivative_id!r} must be one of {sorted(EXPORT_SUFFIXES)}")
        source_digest = hashlib.sha256()
        derivative_digest = hashlib.sha256()
        for file_path, digest in ((source, source_digest), (derivative, derivative_digest)):
            with file_path.open("rb") as file_handle:
                for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        if hmac.compare_digest(source_digest.digest(), derivative_digest.digest()):
            raise ValueError("reviewed derivative has identical content to restricted source")
        if not hmac.compare_digest(derivative_digest.hexdigest(), expected_digest):
            raise ValueError(f"reviewed derivative digest does not match approval for {derivative_id!r}")
        records.append({"source_id": source_id, "derivative_id": derivative_id, "approved": "human", "derivative_sha256": expected_digest})
        item["_path"] = str(derivative)
        item["_suffix"] = suffix
        item["_expected_sha256"] = expected_digest
    if export.exists() or export.is_symlink():
        raise ValueError("export destination already exists; refusing overwrite")
    names = [f"{item['derivative_id']}{item['_suffix']}" for item in approval["approvals"]]
    if len(set(names)) != len(names) or "manifest.json" in names:
        raise ValueError("output filename collision")
    export.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{export.name}.", dir=export.parent))
    try:
        for item, name in zip(approval["approvals"], names, strict=True):
            staged_digest = hashlib.sha256()
            with Path(item["_path"]).open("rb") as source_file, (staging / name).open("xb") as destination:
                for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                    staged_digest.update(chunk)
                    destination.write(chunk)
            if not hmac.compare_digest(staged_digest.hexdigest(), item["_expected_sha256"]):
                raise ValueError(f"derivative changed after approval: {item['derivative_id']!r}")
        (staging / "manifest.json").write_text(json.dumps({"assets": records}, indent=2) + "\n", encoding="utf-8")
        os.rename(staging, export)
    except Exception:
        shutil.rmtree(staging)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restricted", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    args = parser.parse_args()
    try:
        release(args.restricted, args.reviewed, args.export, args.approval)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
