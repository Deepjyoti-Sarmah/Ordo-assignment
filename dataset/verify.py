"""Validate a scene manifest, supermarket inventory or scale-unknown SfM export."""

from __future__ import annotations

import argparse
import csv
import math
import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import scene as manifest
else:
    import scene as manifest


type FisheyeParams = tuple[float, float, float, float, float, float, float, float]
"""fx, fy, cx, cy in pixels, then k1, k2, k3, k4 (dimensionless)."""
type Row4 = tuple[float, float, float, float]
type Matrix4 = tuple[Row4, Row4, Row4, Row4]

# The frame every `ordo sfm` walk ledger declares in `world`, before its units.
SFM_WORLD_FRAME = "floor-aligned output frame, +Z up, floor z = 0"


@dataclass(frozen=True, slots=True)
class FisheyeCamera:
    """One view's OpenCV fisheye calibration in pixel raster coordinates."""

    view: str
    size_px: tuple[int, int]
    params: FisheyeParams


@dataclass(frozen=True, slots=True)
class ViewPose:
    """Row-major optical camera (+X right, +Y down, +Z forward) to scene transform.

    Multiply by a column vector. Translation uses Scene.units; None means the
    exporter explicitly marked this view unregistered.
    """

    view: str
    camera_to_world: Matrix4 | None


@dataclass(frozen=True, slots=True)
class SfmFrame:
    frame_id: int
    timestamp_s: float
    views: tuple[ViewPose, ...]


@dataclass(frozen=True, slots=True)
class SfmLedger:
    """Cameras and frames in ledger order, with view names as calibration keys."""

    walk: str
    reference_view: str
    cameras: tuple[FisheyeCamera, ...]
    frames: tuple[SfmFrame, ...]


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    """Reference camera centre in Scene.units; timestamp in capture seconds."""

    walk: str
    frame_id: int
    timestamp_s: float
    position: manifest.Vector3


@dataclass(frozen=True, slots=True)
class SfmCloud:
    """File-backed points in Scene.units, not a resident array."""

    path: Path
    vertex_count: int
    _offset: int
    _layout: str

    def points(self) -> Iterator[manifest.Vector3]:
        """Stream XYZ in file order (no RGB/support); keep the file open until exhausted or closed.

        Raises SceneValidationError for invalid payload, OSError on read failure.
        The source file must not change after verification.
        """
        vertex = struct.Struct(self._layout)
        with self.path.open("rb") as stream:
            stream.seek(self._offset)
            for start in range(0, self.vertex_count, 16_384):
                size = min(16_384, self.vertex_count - start) * vertex.size
                chunk = stream.read(size)
                if len(chunk) != size:
                    raise manifest.SceneValidationError(
                        f"{self.path}: truncated vertex payload"
                    )
                for index, (x, y, z, *_) in enumerate(
                    vertex.iter_unpack(chunk), start=start
                ):
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        raise manifest.SceneValidationError(
                            f"{self.path}: vertex {index} has non-finite XYZ"
                        )
                    yield x, y, z
            if stream.read(1):
                raise manifest.SceneValidationError(
                    f"{self.path}: extra bytes after declared vertices"
                )


@dataclass(frozen=True, slots=True)
class SfmWalk:
    """An export's materialized ledgers and CSV rows; cloud vertices stay on disk.

    All geometry is in the parent scene's +Z-up floor-aligned frame and units.
    For a joint export, ledgers follow the declared sibling walk order.
    """

    ledgers: tuple[SfmLedger, ...]
    trajectory: tuple[TrajectoryPoint, ...]
    cloud: SfmCloud


@dataclass(frozen=True, slots=True)
class VerifiedDataset:
    scene: manifest.Scene
    walk: SfmWalk | None = None


def _record(path: Path) -> Mapping[str, object]:
    try:
        value = manifest.decode_json(path.read_text(encoding="utf-8"))
    except manifest.SceneValidationError as error:
        raise manifest.SceneValidationError(f"{path}: {error}") from error
    return manifest.json_object(value, str(path))


def _matrix(value: object, where: str) -> Matrix4:
    raw_rows = manifest.json_array(value, where)
    if len(raw_rows) != 4:
        raise manifest.SceneValidationError(f"{where} must be a 4x4 matrix")
    rows: list[Row4] = []
    for i, raw in enumerate(raw_rows):
        row = manifest.json_array(raw, f"{where}[{i}]")
        if len(row) != 4:
            raise manifest.SceneValidationError(f"{where}[{i}] must have four numbers")
        a, b, c, d = (
            manifest.finite_number(v, f"{where}[{i}][{j}]") for j, v in enumerate(row)
        )
        rows.append((a, b, c, d))
    first, second, third, last = rows
    if last != (0, 0, 0, 1):
        raise manifest.SceneValidationError(f"{where} must have last row [0, 0, 0, 1]")
    return first, second, third, last


def _camera_to_world(value: object, where: str) -> Matrix4:
    matrix = _matrix(value, where)
    (a, b, c, _), (d, e, f, _), (g, h, i, _) = matrix[:3]
    # Float serialization permits roundoff, not rescaling or reflection.
    cross = (b * f - c * e, c * d - a * f, a * e - b * d)
    checks = (math.hypot(a, b, c), math.hypot(d, e, f), math.hypot(g, h, i))
    if not all(math.isclose(norm, 1.0, abs_tol=1e-6) for norm in checks) or not all(
        math.isclose(u, v, abs_tol=1e-6) for u, v in zip(cross, (g, h, i), strict=True)
    ):
        raise manifest.SceneValidationError(f"{where} must contain a proper rotation")
    return matrix


def _camera(value: object, *, view: str, where: str) -> FisheyeCamera:
    camera = manifest.json_object(value, where)
    if camera.get("model") != "OPENCV_FISHEYE":
        raise manifest.SceneValidationError(f"{where}.model must be OPENCV_FISHEYE")
    dims = manifest.json_array(camera.get("size_px"), f"{where}.size_px")
    if len(dims) != 2:
        raise manifest.SceneValidationError(
            f"{where}.size_px must contain width and height"
        )
    width, height = (manifest.exact_integer(v) for v in dims)
    if width is None or height is None or min(width, height) < 1:
        raise manifest.SceneValidationError(
            f"{where}.size_px must contain positive integers"
        )
    values = [
        manifest.finite_number(v, f"{where}.params[{i}]")
        for i, v in enumerate(
            manifest.json_array(camera.get("params"), f"{where}.params")
        )
    ]
    if len(values) != 8 or min(values[:2]) <= 0:
        raise manifest.SceneValidationError(
            f"{where}.params must have eight fisheye parameters with positive focal lengths"
        )
    fx, fy, cx, cy, k1, k2, k3, k4 = values
    return FisheyeCamera(view, (width, height), (fx, fy, cx, cy, k1, k2, k3, k4))


def _check_world(path: Path, data: Mapping[str, object], *, required: bool) -> None:
    """Require the declared output frame with scale-unknown units in `world`.

    A ledger without `world` passes only when not required (the joint summary,
    which ordo sfm writes without one; its sibling walk ledgers carry it).
    """
    if "world" not in data and not required:
        return
    world = data.get("world")
    if not isinstance(world, str):
        raise manifest.SceneValidationError(
            f"{path}: world must be a string declaring the output frame and units"
        )
    declared = manifest.declared_length_units(world)
    if declared != frozenset({manifest.SFM_LENGTH_UNITS}):
        raise manifest.SceneValidationError(
            f"{path}: world {world!r} declares units {sorted(declared)}, but"
            f" scene.json declares {manifest.SFM_UNITS!r} (expected 'units sfm')"
        )
    if not world.startswith(SFM_WORLD_FRAME):
        raise manifest.SceneValidationError(
            f"{path}: world {world!r} is not the frame {SFM_WORLD_FRAME!r}"
        )


def _ledger(path: Path, data: Mapping[str, object]) -> SfmLedger:
    _check_world(path, data, required=True)
    summary = manifest.json_object(data.get("summary"), f"{path}: summary")
    intrinsics = manifest.json_object(data.get("intrinsics"), f"{path}: intrinsics")
    reference = summary.get("reference_view")
    if not isinstance(reference, str) or reference not in intrinsics:
        raise manifest.SceneValidationError(f"{path}: reference_view has no intrinsics")
    cameras = tuple(
        _camera(value, view=view, where=f"{path}: intrinsics.{view}")
        for view, value in intrinsics.items()
    )
    frames: list[SfmFrame] = []
    ids: set[int] = set()
    for i, value in enumerate(
        manifest.json_array(data.get("frames"), f"{path}: frames")
    ):
        where = f"{path}: frames[{i}]"
        frame = manifest.json_object(value, where)
        frame_id = manifest.exact_integer(frame.get("frame_id"))
        if (
            frame_id is None
            or not 0 <= frame_id <= manifest.MAX_FRAME_ID
            or frame_id in ids
        ):
            raise manifest.SceneValidationError(
                f"{where}.frame_id must be a unique non-negative safe integer"
            )
        ids.add(frame_id)
        timestamp = manifest.finite_number(
            frame.get("timestamp_s"), f"{where}.timestamp_s"
        )
        views = manifest.json_object(frame.get("views"), f"{where}.views")
        if reference not in views or not intrinsics.keys() <= views.keys():
            raise manifest.SceneValidationError(
                f"{where}.views must include every calibrated view"
            )
        poses: list[ViewPose] = []
        for view, entry in views.items():
            location = f"{where}.views.{view}.pose"
            raw = manifest.json_object(entry, f"{where}.views.{view}")
            if "pose" not in raw:
                raise manifest.SceneValidationError(
                    f"{location} is missing (use null for an unregistered view)"
                )
            pose = raw["pose"]
            matrix = None
            if pose is not None:
                if view not in intrinsics:
                    raise manifest.SceneValidationError(
                        f"{location} has no matching intrinsics"
                    )
                transform = manifest.json_object(pose, location)
                matrix = _camera_to_world(
                    transform.get("camera_to_world"), f"{location}.camera_to_world"
                )
            poses.append(ViewPose(view, matrix))
        frames.append(SfmFrame(frame_id, timestamp, tuple(poses)))
    ledger = SfmLedger(path.parent.name, reference, cameras, tuple(frames))
    if not any(_reference_points(ledger)):
        raise manifest.SceneValidationError(f"{path}: no posed reference frames")
    return ledger


def _ledgers(directory: Path) -> tuple[SfmLedger, ...]:
    path = directory / "ledger.json"
    data = _record(path)
    if "walks" not in data:
        return (_ledger(path, data),)
    _check_world(path, data, required=False)
    _matrix(data.get("out_from_sfm"), f"{path}: out_from_sfm")
    ledgers: list[SfmLedger] = []
    names: set[str] = set()
    for name in manifest.json_array(data["walks"], f"{path}: walks"):
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or name in names
            or name == directory.name
        ):
            raise manifest.SceneValidationError(
                f"{path}: walks must name distinct sibling walk directories"
            )
        sibling = directory.parent / name / "ledger.json"
        if sibling.resolve() != sibling:
            raise manifest.SceneValidationError(
                f"{path}: {name!r} must be a direct sibling ledger, not a symlink"
            )
        names.add(name)
        ledgers.append(_ledger(sibling, _record(sibling)))
    if not names:
        raise manifest.SceneValidationError(
            f"{path}: joint ledger must reference at least one walk"
        )
    return tuple(ledgers)


def _reference_points(ledger: SfmLedger) -> Iterator[TrajectoryPoint]:
    for frame in ledger.frames:
        for view in frame.views:
            matrix = view.camera_to_world
            if view.view == ledger.reference_view and matrix is not None:
                position = matrix[0][3], matrix[1][3], matrix[2][3]
                yield TrajectoryPoint(
                    ledger.walk, frame.frame_id, frame.timestamp_s, position
                )


def _trajectory(
    path: Path, *, ledgers: Sequence[SfmLedger], scene: manifest.Scene
) -> tuple[TrajectoryPoint, ...]:
    expected = tuple(point for ledger in ledgers for point in _reference_points(ledger))
    if len(expected) != len(scene.path):
        raise manifest.SceneValidationError(
            f"{path.parent / 'scene.json'}: path and posed reference frame counts differ"
        )
    columns = (
        "walk,frame_id,timestamp_s,x_sfm,y_sfm,z_sfm,height_above_plan_floor_sfm".split(
            ","
        )
    )
    rows: list[TrajectoryPoint] = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, None)
            if header != columns:
                other_units = {
                    name.rsplit("_", 1)[1]
                    for name in header or ()
                    if re.fullmatch(r"[xyz]_[A-Za-z]+", name)
                } - {manifest.SFM_LENGTH_UNITS}
                if other_units:
                    raise manifest.SceneValidationError(
                        f"{path}: coordinate columns declare units {sorted(other_units)},"
                        f" but scene.json declares {manifest.SFM_UNITS!r} (expected x_sfm)"
                    )
                raise manifest.SceneValidationError(
                    f"{path}: expected columns {', '.join(columns)}"
                )
            for row in reader:
                where = f"{path}:{reader.line_num}"
                i = len(rows)
                if len(row) != len(columns) or i >= len(expected):
                    raise manifest.SceneValidationError(
                        f"{where}: unexpected trajectory row length or count"
                    )
                walk, ident, *values = row
                try:
                    frame_id = int(ident)
                    timestamp, x, y, z, height = (float(v) for v in values)
                except ValueError as error:
                    raise manifest.SceneValidationError(
                        f"{where}: invalid numeric trajectory value"
                    ) from error
                if not all(math.isfinite(v) for v in (timestamp, x, y, z, height)):
                    raise manifest.SceneValidationError(
                        f"{where}: non-finite trajectory value"
                    )
                point = expected[i]
                # The exporter rounds CSV coordinates and timestamps to six decimals.
                if (walk, frame_id) != (
                    point.walk,
                    point.frame_id,
                ) or not _rounded_matches(
                    (timestamp, x, y, z), (point.timestamp_s, *point.position)
                ):
                    raise manifest.SceneValidationError(
                        f"{where}: row does not match its reference pose in ledger.json"
                    )
                if height != z or not _rounded_matches((x, y, z), scene.path[i]):
                    raise manifest.SceneValidationError(
                        f"{where}: coordinates disagree with scene path or floor height"
                    )
                rows.append(TrajectoryPoint(walk, frame_id, timestamp, (x, y, z)))
        except csv.Error as error:
            raise manifest.SceneValidationError(
                f"{path}:{reader.line_num}: invalid CSV: {error}"
            ) from error
    if len(rows) != len(expected):
        raise manifest.SceneValidationError(f"{path}: missing trajectory rows")
    return tuple(rows)


def _rounded_matches(
    csv_values: tuple[float, ...], full_precision: tuple[float, ...]
) -> bool:
    return csv_values == tuple(round(value, 6) for value in full_precision)


def _cloud(path: Path) -> SfmCloud:
    # Only the point-only binary layouts emitted by ordo sfm, not arbitrary PLY meshes.
    xyz = [b"property float x", b"property float y", b"property float z"]
    rgb = [b"property uchar red", b"property uchar green", b"property uchar blue"]
    support = [b"property ushort view_support"]
    with path.open("rb") as stream:
        lines: list[bytes] = []
        comments: list[str] = []
        for _ in range(64):
            line = stream.readline(1024).rstrip(b"\r\n")
            if line == b"end_header":
                break
            if not line:
                raise manifest.SceneValidationError(
                    f"{path}: invalid or unterminated PLY header"
                )
            if line.startswith(b"comment "):
                comments.append(line[8:].decode("ascii", errors="replace"))
            else:
                lines.append(line)
        else:
            raise manifest.SceneValidationError(f"{path}: PLY header exceeds 64 lines")
        declared = {
            unit for text in comments for unit in manifest.declared_length_units(text)
        }
        if declared != {manifest.SFM_LENGTH_UNITS}:
            raise manifest.SceneValidationError(
                f"{path}: header comments declare units {sorted(declared)}, but"
                f" scene.json declares {manifest.SFM_UNITS!r} (expected 'units sfm')"
            )
        if len(lines) < 3 or lines[:2] != [b"ply", b"format binary_little_endian 1.0"]:
            raise manifest.SceneValidationError(
                f"{path}: expected binary little-endian PLY 1.0"
            )
        count = re.fullmatch(rb"element vertex ([0-9]{1,15})", lines[2])
        if count is None or int(count[1]) <= 0:
            raise manifest.SceneValidationError(
                f"{path}: expected a positive vertex count"
            )
        properties = lines[3:]
        if properties == xyz + rgb + support:
            layout = "<fffBBBH"
        elif properties == xyz + support:
            layout = "<fffH"
        else:
            raise manifest.SceneValidationError(
                f"{path}: expected SfM XYZ, optional RGB, and view_support properties"
            )
        cloud = SfmCloud(path, int(count[1]), stream.tell(), layout)
    for _ in cloud.points():
        pass
    return cloud


def verify_dataset(path: Path) -> VerifiedDataset:
    """Load a manifest, or verify a scale-unknown `ordo sfm` export in place.

    A directory or an SfM `scene.json` also requires valid poses, trajectory and
    cloud. The cloud is scanned without materializing it. Every unit declaration
    must agree with the scene's scale-unknown units: scene.json `path_sfm` (never
    `path_m`), each walk ledger's `world`, the PLY header comments (`units sfm`)
    and the trajectory `x_sfm` columns. Other manifest files
    (including inventory.json) are checked by load_scene; image bytes are never
    opened. Raises SceneValidationError on invalid data, OSError on read failure.
    """
    path = path.resolve()
    is_directory = path.is_dir()
    scene_file = path / "scene.json" if is_directory else path
    try:
        scene = manifest.load_scene(scene_file)
    except manifest.SceneValidationError as error:
        raise manifest.SceneValidationError(f"{scene_file}: {error}") from error
    if not is_directory and not (
        path.name == "scene.json" and scene.units == manifest.SFM_UNITS
    ):
        return VerifiedDataset(scene)
    if scene.units != manifest.SFM_UNITS or scene.up_axis != "z" or not scene.path:
        raise manifest.SceneValidationError(
            f"{scene_file}: expected scale-unknown SfM units, +Z up, and a non-empty path"
        )
    if "path_sfm" not in _record(scene_file):
        # load_scene admits path_m with SfM units only for inventories that declare
        # length_units "sfm"; ordo sfm always writes a walk's path as path_sfm.
        raise manifest.SceneValidationError(
            f"{scene_file}: an SfM walk scene must store its path as path_sfm, not path_m"
        )
    directory = scene_file.parent
    ledgers = _ledgers(directory)
    trajectory = _trajectory(directory / "trajectory.csv", ledgers=ledgers, scene=scene)
    cloud = _cloud(directory / "cloud.ply")
    return VerifiedDataset(scene, SfmWalk(ledgers, trajectory, cloud))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).parent / "example/scene.json",
    )
    args = parser.parse_args()
    try:
        result = verify_dataset(args.input)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    scene = result.scene
    summary = f"valid scene v{scene.version}: {scene.units}; {len(scene.path)} path points, {len(scene.objects)} objects"
    if result.walk is not None:
        walk = result.walk
        summary += f"; {len(walk.ledgers)} walk ledger(s), {len(walk.trajectory)} trajectory rows, {walk.cloud.vertex_count} cloud vertices"
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
