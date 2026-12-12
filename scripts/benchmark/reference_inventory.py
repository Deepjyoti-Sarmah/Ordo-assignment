"""Bounded-memory inventory of a deliberately narrow ASCII vertex-only PLY."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_HEADER_BYTES = 1_048_576
MAX_LINE_BYTES = 4096
MAX_POINTS = 1_000_000_000
SCALARS = {"char", "uchar", "short", "ushort", "int", "uint", "float", "double"}
INTEGER_RANGES = {"char": (-128, 127), "uchar": (0, 255), "short": (-32768, 32767), "ushort": (0, 65535), "int": (-(2**31), 2**31 - 1), "uint": (0, 2**32 - 1)}
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class Inventory:
    vertex_count: int
    finite_xyz_count: int
    minimum_xyz: tuple[float, float, float]
    maximum_xyz: tuple[float, float, float]
    sha256: str


def _error(path: Path, line: int, message: str) -> ValueError:
    return ValueError(f"{path}:{line}: {message}")


def _parse_scalar(token: str, kind: str, *, path: Path, line: int) -> float | int:
    try:
        if kind in INTEGER_RANGES:
            if not re.fullmatch(r"[+-]?[0-9]+", token):
                raise ValueError
            value = int(token)
            lower, upper = INTEGER_RANGES[kind]
            if not lower <= value <= upper:
                raise ValueError
            return value
        value_float = float(token)
        if not math.isfinite(value_float):
            raise ValueError
        return value_float
    except ValueError as error:
        raise _error(path, line, f"invalid {kind} scalar {token!r}") from error


def inventory_ply(path: Path, *, max_points: int = MAX_POINTS) -> Inventory:
    """Validate and stream an ASCII 1.0 vertex-only PLY; digest every accepted byte."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header = bytearray()
        header_lines: list[bytes] = []
        while True:
            raw = stream.readline(MAX_LINE_BYTES + 1)
            if not raw:
                raise _error(path, len(header_lines) + 1, "truncated header (missing end_header)")
            if len(raw) > MAX_LINE_BYTES:
                raise _error(path, len(header_lines) + 1, "line exceeds size limit")
            header.extend(raw)
            if len(header) > MAX_HEADER_BYTES:
                raise _error(path, len(header_lines) + 1, "header exceeds size limit")
            header_lines.append(raw)
            if raw.rstrip(b"\r\n") == b"end_header":
                break
        try:
            lines = [entry.decode("ascii").rstrip("\r\n") for entry in header_lines]
        except UnicodeDecodeError as error:
            raise _error(path, len(header_lines), "header is not ASCII") from error
        if not lines or lines[0] != "ply":
            raise _error(path, 1, "expected ply magic")
        formats = [index for index, text in enumerate(lines, 1) if text.split()[:1] == ["format"]]
        if len(formats) != 1 or lines[formats[0] - 1].split() != ["format", "ascii", "1.0"]:
            raise _error(path, formats[0] if formats else 1, "expected exactly one format ascii 1.0")
        elements: list[tuple[int, list[str]]] = []
        properties: list[tuple[str, str, int]] = []
        vertex_active = False
        count = -1
        for number, text in enumerate(lines[1:-1], 2):
            words = text.split()
            if not words or words[0] in ("comment", "obj_info", "format"):
                continue
            if words[0] == "element":
                if len(words) != 3 or words[1] != "vertex" or not re.fullmatch(r"[0-9]+", words[2]):
                    raise _error(path, number, "only one well-formed element vertex is supported")
                elements.append((number, words))
                count = int(words[2])
                vertex_active = True
            elif words[0] == "property":
                if not vertex_active or len(words) != 3 or words[1] not in SCALARS or not IDENTIFIER.fullmatch(words[2]):
                    raise _error(path, number, "expected scalar property inside vertex element")
                if any(item[0] == words[2] for item in properties):
                    raise _error(path, number, f"duplicate property {words[2]}")
                properties.append((words[2], words[1], number))
            else:
                raise _error(path, number, f"unsupported header directive {words[0]!r}")
        if len(elements) != 1:
            raise _error(path, elements[-1][0] if elements else 1, "expected exactly one vertex element")
        if not 0 <= count <= min(max_points, MAX_POINTS):
            raise _error(path, elements[0][0], f"vertex count outside allowed range 0..{min(max_points, MAX_POINTS)}")
        names = [item[0] for item in properties]
        if any(axis not in names for axis in ("x", "y", "z")):
            raise _error(path, elements[0][0], "vertex properties must include x, y, and z")
        indices = tuple(names.index(axis) for axis in ("x", "y", "z"))
        low, high = [math.inf] * 3, [-math.inf] * 3
        digest.update(header)
        for record in range(count):
            line = len(header_lines) + record + 1
            raw = stream.readline(MAX_LINE_BYTES + 1)
            if not raw:
                raise _error(path, line, f"truncated vertex record {record}")
            if len(raw) > MAX_LINE_BYTES:
                raise _error(path, line, "vertex record exceeds size limit")
            digest.update(raw)
            try:
                fields = raw.decode("ascii").split()
            except UnicodeDecodeError as error:
                raise _error(path, line, "vertex record is not ASCII") from error
            if len(fields) != len(properties):
                raise _error(path, line, f"expected {len(properties)} scalar fields, got {len(fields)}")
            values = [_parse_scalar(token, kind, path=path, line=line) for token, (_, kind, _) in zip(fields, properties, strict=True)]
            xyz = [float(values[index]) for index in indices]
            if not all(math.isfinite(value) for value in xyz):
                raise _error(path, line, "non-finite XYZ")
            for index, value in enumerate(xyz):
                low[index] = min(low[index], value)
                high[index] = max(high[index], value)
        if stream.read(1):
            raise _error(path, len(header_lines) + count + 1, "unexpected bytes after declared vertex records")
    if count == 0:
        raise _error(path, len(header_lines), "PLY contains no vertices; bounds are undefined")
    return Inventory(count, count, tuple(low), tuple(high), digest.hexdigest())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    args = parser.parse_args()
    try:
        result = inventory_ply(args.ply)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
