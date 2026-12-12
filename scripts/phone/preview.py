#!/usr/bin/env python3
"""Export a local COLMAP text model's registered camera centres as ASCII PLY."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read manifest {path}: {error}") from error


def valid_name(name: str) -> bool:
    return bool(name) and name not in {".", ".."} and Path(name).name == name and "\\" not in name


def read_timestamp(value: object, *, path: Path, field: str) -> int | float:
    try:
        finite = math.isfinite(value) if isinstance(value, float) else isinstance(value, int) and math.isfinite(float(value))
    except OverflowError:
        finite = False
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite or value < 0:
        raise ValueError(f"{path}: invalid {field}; expected a finite nonnegative number")
    return value


def read_frames(path: Path) -> dict[str, int | float]:
    value = load_json(path)
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a list of frame records")
    frames: dict[str, float] = {}
    for row, record in enumerate(value, 1):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: row {row}: expected frame record")
        name = record.get("image")
        if not isinstance(name, str) or not valid_name(name):
            raise ValueError(f"{path}: row {row}: invalid image name")
        if name in frames:
            raise ValueError(f"{path}: row {row}: duplicate image {name!r}")
        frames[name] = read_timestamp(record.get("source_time_seconds"), path=path, field=f"row {row} source_time_seconds")
    return frames


def read_poses(path: Path) -> list[tuple[int, str, tuple[float, float, float]]]:
    result: list[tuple[int, str, tuple[float, float, float]]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"cannot read poses {path}: {error}") from error
    index = 0
    ids: set[int] = set()
    names: set[str] = set()
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 10:
            raise ValueError(f"{path}:{index}: expected COLMAP image pose with 10 fields")
        try:
            image_id = int(fields[0]); qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:8])
        except ValueError as error:
            raise ValueError(f"{path}:{index}: malformed pose values") from error
        name = fields[9]
        norm = math.hypot(qw, qx, qy, qz)
        if image_id <= 0 or image_id in ids or not valid_name(name) or name in names or not all(math.isfinite(v) for v in (norm, tx, ty, tz)) or norm == 0:
            raise ValueError(f"{path}:{index}: invalid/duplicate image ID, name, or quaternion")
        ids.add(image_id); names.add(name)
        qw,qx,qy,qz = qw/norm,qx/norm,qy/norm,qz/norm
        # Each component is a column of the world-to-camera rotation dotted with -t.
        cx = -((1-2*(qy*qy+qz*qz))*tx + 2*(qx*qy+qw*qz)*ty + 2*(qx*qz-qw*qy)*tz)
        cy = -(2*(qx*qy-qw*qz)*tx + (1-2*(qx*qx+qz*qz))*ty + 2*(qy*qz+qw*qx)*tz)
        cz = -(2*(qx*qz+qw*qy)*tx + 2*(qy*qz-qw*qx)*ty + (1-2*(qx*qx+qy*qy))*tz)
        if not all(math.isfinite(value) for value in (cx, cy, cz)):
            raise ValueError(f"{path}:{index}: nonfinite camera centre")
        result.append((image_id, name, (cx, cy, cz)))
        # COLMAP writes exactly one observation row per pose, even with zero keypoints.
        if index == len(lines) or lines[index].lstrip().startswith("#") or len(lines[index].split()) % 3:
            raise ValueError(f"{path}:{index + 1}: expected COLMAP observation row after pose for {name}")
        index += 1
    if not result:
        raise ValueError(f"{path}: no registered poses")
    return result


def read_points(path: Path) -> list[tuple[float, float, float, int, int, int]]:
    points: list[tuple[float, float, float, int, int, int]] = []
    try:
        stream = path.open(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"cannot read points {path}: {error}") from error
    with stream:
      for line_no, line in enumerate(stream, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8 or (len(fields) - 8) % 2:
            raise ValueError(f"{path}:{line_no}: malformed point/track row")
        try:
            point_id = int(fields[0])
            x,y,z = map(float, fields[1:4]); error = float(fields[7])
            r,g,b = map(int, fields[4:7])
            track = [int(value) for value in fields[8:]]
        except ValueError as error:
            raise ValueError(f"{path}:{line_no}: malformed point ID, coordinates, reprojection error, color, or track") from error
        if point_id <= 0 or not math.isfinite(error) or error < 0:
            raise ValueError(f"{path}:{line_no}: invalid point ID or reprojection error")
        if any(value < 0 for value in track):
            raise ValueError(f"{path}:{line_no}: track image IDs and point2D indices must be nonnegative")
        if not all(math.isfinite(v) and abs(v) <= 3.402823466e38 for v in (x,y,z)) or any(c < 0 or c > 255 for c in (r,g,b)):
            raise ValueError(f"{path}:{line_no}: invalid point coordinates/color")
        if len(points) >= 100_000:
            raise ValueError(f"{path}:{line_no}: point limit exceeded (100000)")
        points.append((x,y,z,r,g,b))
    return points


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="P01 run directory")
    parser.add_argument("--output", type=Path, required=True, help="ASCII PLY path")
    parser.add_argument("--points", action="store_true", help="include points3D.txt vertices")
    args = parser.parse_args()
    try:
        root = args.run.expanduser().resolve()
        frames = read_frames(root / "frames.json")
        reg = load_json(root / "registration.json")
        if not isinstance(reg, dict) or not isinstance(reg.get("model_coverage"), list):
            raise ValueError(f"{root}/registration.json: expected model_coverage list")
        times: dict[str, float] = {}
        if len(reg["model_coverage"]) > len(frames):
            raise ValueError("registration manifest has more rows than frames.json")
        for row in reg["model_coverage"]:
            if not isinstance(row, dict):
                raise ValueError(f"{root}/registration.json: row {len(times) + 1}: expected object")
            name = row.get("image")
            if not isinstance(name, str) or not valid_name(name):
                raise ValueError(f"{root}/registration.json: row {len(times) + 1}: invalid image name")
            if name in times:
                raise ValueError(f"{root}/registration.json: row {len(times) + 1}: duplicate image {name!r}")
            times[name] = read_timestamp(row.get("source_time_seconds"), path=root / "registration.json", field=f"row {len(times) + 1} source_time_seconds")
        poses = read_poses(root / "model.txt" / "images.txt")
        if any(abs(value) > 3.402823466e38 for _, _, centre in poses for value in centre):
            raise ValueError("camera centre exceeds finite float32 PLY range")
        pose_names = {name for _, name, _ in poses}
        if set(times) != pose_names:
            raise ValueError(f"registration names and COLMAP pose names differ: registration-only={sorted(set(times) - pose_names)}, pose-only={sorted(pose_names - set(times))}")
        if not set(times) <= frames.keys():
            raise ValueError(f"registered names absent from frames.json: {sorted(set(times) - frames.keys())}")
        mismatched_times = sorted(name for name in times if type(times[name]) is not type(frames[name]) or times[name] != frames[name])
        if mismatched_times:
            raise ValueError(f"registered source times disagree with frames.json for: {mismatched_times}")
        poses.sort(key=lambda pose: (times[pose[1]], pose[0]))
        points = read_points(root / "model.txt" / "points3D.txt") if args.points else []
        vertices = [(centre, (255,80,35)) for _,_,centre in poses] + [((x,y,z),(r,g,b)) for x,y,z,r,g,b in points]
        requested_output = args.output.expanduser().absolute()
        output = requested_output.resolve()
        protected_paths = [root, root / "frames.json", root / "registration.json", root / "model.txt"]
        if any(output == protected or output.is_relative_to(protected) for protected in protected_paths):
            raise ValueError(f"output must be outside the input run: {output}")
        # Resolve existing parent symlinks before consulting Git's ignore policy.
        parent = requested_output.parent.resolve()
        output = parent / requested_output.name
        if output.exists() or requested_output.is_symlink():
            raise ValueError(f"refusing to overwrite existing output: {requested_output}")
        probe = parent
        while not probe.exists():
            probe = probe.parent
        try:
            import subprocess
            check = subprocess.run(["git", "check-ignore", "-q", "--", str(output)], cwd=probe, check=False)
            if check.returncode == 1:
                raise ValueError(f"refusing unignored Git output path: {output}")
        except OSError as error:
            raise ValueError(f"cannot verify Git ignore status for output: {error}") from error
        parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise ValueError(f"refusing to overwrite existing output: {output}")
        try:
            stream = output.open("x", encoding="ascii")
        except FileExistsError as error:
            raise ValueError(f"refusing to overwrite existing output: {output}") from error
        with stream:
            stream.write("ply\nformat ascii 1.0\n")
            stream.write(f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for (x,y,z),(r,g,b) in vertices:
                stream.write(f"{x:.9g} {y:.9g} {z:.9g} {r} {g} {b}\n")
        print(f"Registered coverage: {len(poses)}/{len(frames)} frames; times use source_time_seconds. Coordinates: unscaled arbitrary SfM units (not metric, not gravity-aligned). Exported {len(poses)} visible camera centres and {len(points)} sparse points to {output}.")
        return 0
    except (OSError, ValueError) as error:
        print(f"phone preview: {error}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
