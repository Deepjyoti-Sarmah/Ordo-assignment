"""Read `ordo map` and `ordo objects` outputs for change detection.

This module is the only place that knows the on-disk layout of those outputs,
which were still being finalised when change detection was written. Every
accepted alias is listed in ``ADAPTER_ASSUMPTIONS`` and copied into the change
report, so a format change means editing this file and that list only.

Coordinate conventions exposed to callers:

* All positions are metres in the walk's own native capture world frame
  (gravity-aligned; the up axis is estimated downstream). Two walks share no
  frame.
* ``CameraFrame.camera_to_world`` maps optical camera coordinates (+X right,
  +Y down, +Z forward, as in ``ordo.capture``) to that world frame.
"""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

type FrameId = str

# Stray Scanner legacy depth raster with the sample's shared calibration
# (fx=1337.27 at 1920 px, scaled to 256 px). Used only when a trajectory
# carries no intrinsics; the report records when this fallback was used.
_DEFAULT_INTRINSICS = (178.30, 178.30, 128.53, 95.57, 256, 192)

ADAPTER_ASSUMPTIONS: tuple[str, ...] = (
    "Map dir: point cloud is cloud.ply, else the single *.ply; ascii or "
    "binary_little_endian; vertex x/y/z in metres in the walk's native world "
    "frame; colours and other vertex properties are ignored.",
    "Map dir: an ordo sfm ledger.json (summary.reference_view set) gives "
    "frames[].views[<reference view>].pose.camera_to_world; that view's fisheye "
    "fx, fy, cx, cy are used as a pinhole, which under-counts visibility; "
    "positions are SfM units, so pass --scale-unknown. When its world text "
    "declares '+Z up' and 'floor z = 0', up is (0, 0, 1) and the floor is z = 0 "
    "instead of being estimated from the cloud.",
    "Map dir: camera poses come from ordo map's ledger.json (frames[].pose."
    "camera_to_world 4x4, frames[].intrinsics_depth_px + depth_size_px; "
    "unposed frames skipped), else trajectory.json (list, or object with "
    "'frames'/'poses'/'trajectory'), else trajectory.csv (frame_id|frame, x, "
    "y, z, qx, qy, qz, qw). ordo map's position-only trajectory.csv is not "
    "used when ledger.json exists.",
    "Trajectory pose: 'camera_to_world' 4x4 row-major, or 'rotation' 3x3 + "
    "'translation_m', or position ('translation_m'|'position_m'|'position'|"
    "x/y/z) + quaternion ('quaternion_xyzw' or qx/qy/qz/qw); optical camera "
    "+X right, +Y down, +Z forward.",
    "Intrinsics: per-frame or top-level 'intrinsics' {fx, fy, cx, cy, width, "
    "height} in the raster they describe; if absent, the Stray Scanner 256x192 "
    "depth-raster default is used and reported.",
    "Each walk's world is gravity-aligned (ARKit/ARCore); the up axis is "
    "estimated per walk from the cloud and trajectory, not assumed.",
    "Objects dir: inventory.json is a list or an object with 'instances'/"
    "'objects'; each instance has id ('instance_id'|'id'), class ('class'|"
    "'class_name'|'label'), centroid ('centroid_m'|'centroid'|'position_m'), "
    "optional AABB ('aabb_m'|'aabb' {min|min_m,max|max_m} or "
    "'aabb_min_m'/'aabb_max_m'), frame IDs ('frame_ids'|'supporting_frame_ids'"
    "|'frames', else each evidence entry's frame_id), evidence "
    "('evidence_frames'|'evidence'|'evidence_paths', strings or {path|image}).",
    "Evidence paths are relative to the objects dir and already blurred by "
    "the objects step; they are reported, never opened or copied.",
)


class WalkOutputError(ValueError):
    """A map or objects output was missing or did not match the adapter."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PinholeCamera:
    """Pinhole intrinsics in pixels of a width x height raster (u right, v down)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraFrame:
    """One trajectory sample; ``camera_to_world`` is a read-only 4x4 float64."""

    frame_id: FrameId
    camera_to_world: NDArray[np.float64]
    camera: PinholeCamera


@dataclass(frozen=True, slots=True, kw_only=True)
class WalkMap:
    """A walk's cloud (read-only (N, 3) float64 metres) and camera trajectory."""

    points_m: NDArray[np.float64]
    frames: tuple[CameraFrame, ...]
    used_default_intrinsics: bool
    # Set when the map declares a floor-aligned frame (``ordo sfm``: +Z up,
    # floor z = 0); callers use it instead of estimating up from the cloud.
    declared_up: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectInstance:
    """One physical object in its walk's native world frame (metres)."""

    instance_id: str
    class_name: str
    centroid_m: tuple[float, float, float]
    half_extent_m: float
    frame_ids: tuple[FrameId, ...]
    evidence_paths: tuple[str, ...]


def read_walk_map(directory: Path) -> WalkMap:
    """Load the cloud and trajectory of one walk; raise WalkOutputError on mismatch."""
    points = _read_ply_xyz(_find_cloud(directory))
    frames, defaulted = _read_trajectory(directory)
    if not frames:
        raise WalkOutputError(f"{directory}: trajectory has no frames")
    return WalkMap(
        points_m=points,
        frames=frames,
        used_default_intrinsics=defaulted,
        declared_up=_declared_up(directory),
    )


def _declared_up(directory: Path) -> tuple[float, float, float] | None:
    """(0, 0, 1) when ledger.json's ``world`` declares +Z up with floor z = 0."""
    path = directory / "ledger.json"
    if not path.is_file():
        return None
    top = _as_object(_load_json(path))
    world = top.get("world") if top is not None else None
    if isinstance(world, str) and "+Z up" in world and "floor z = 0" in world:
        return (0.0, 0.0, 1.0)
    return None


def read_inventory(directory: Path) -> tuple[ObjectInstance, ...]:
    """Load Object Instances from ``inventory.json`` in an objects output dir."""
    path = directory / "inventory.json"
    data = _load_json(path)
    top = _as_object(data)
    if top is not None:
        data = _first(top, ("instances", "objects"), path=path, what="instances")
    items = _as_list(data)
    if items is None:
        raise WalkOutputError(f"{path}: expected a list of instances")
    instances: list[ObjectInstance] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        context = f"{path}: instance {index}"
        raw = _as_object(item)
        if raw is None:
            raise WalkOutputError(f"{context}: expected an object")
        instance_id = str(_first(raw, ("instance_id", "id"), path=context))
        if instance_id in seen:
            raise WalkOutputError(f"{context}: duplicate instance id {instance_id}")
        seen.add(instance_id)
        class_name = _first(raw, ("class", "class_name", "label"), path=context)
        if not isinstance(class_name, str) or not class_name:
            raise WalkOutputError(f"{context}: class must be a non-empty string")
        centroid = _vector(
            _first(raw, ("centroid_m", "centroid", "position_m"), path=context),
            context=f"{context} centroid",
        )
        evidence = _list(raw, ("evidence_frames", "evidence", "evidence_paths"))
        frames = _list(raw, ("frame_ids", "supporting_frame_ids", "frames"))
        if not frames:
            # ordo objects lists frames only inside its evidence entries.
            frames = [
                table["frame_id"]
                for table in map(_as_object, evidence)
                if table is not None and "frame_id" in table
            ]
        instances.append(
            ObjectInstance(
                instance_id=instance_id,
                class_name=class_name,
                centroid_m=centroid,
                half_extent_m=_half_extent(raw, context=context),
                frame_ids=tuple(_frame_id(item, context=context) for item in frames),
                evidence_paths=tuple(
                    _evidence_path(item, context=context) for item in evidence
                ),
            )
        )
    return tuple(instances)


def _find_cloud(directory: Path) -> Path:
    preferred = directory / "cloud.ply"
    if preferred.is_file():
        return preferred
    candidates = sorted(directory.glob("*.ply"))
    if len(candidates) != 1:
        raise WalkOutputError(
            f"{directory}: expected cloud.ply or exactly one *.ply, found {len(candidates)}"
        )
    return candidates[0]


_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _read_ply_xyz(path: Path) -> NDArray[np.float64]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise WalkOutputError(f"{path}: {exc}") from exc
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise WalkOutputError(f"{path}: not a PLY file")
    body_start = raw.index(b"\n", end) + 1
    header = raw[:end].decode("ascii", errors="replace").splitlines()
    fmt = ""
    count = -1
    properties: list[tuple[str, str]] = []
    in_vertex = False
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            if count >= 0 and not in_vertex:
                continue
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                count = int(parts[2])
            elif count < 0:
                raise WalkOutputError(f"{path}: vertex must be the first element")
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list" or parts[1] not in _PLY_TYPES:
                raise WalkOutputError(f"{path}: unsupported vertex property {line!r}")
            properties.append((parts[2], _PLY_TYPES[parts[1]]))
    names = [name for name, _ in properties]
    if count < 0 or not {"x", "y", "z"} <= set(names):
        raise WalkOutputError(f"{path}: expected vertex x, y, z properties")
    if fmt == "binary_little_endian":
        dtype = np.dtype([(name, "<" + code) for name, code in properties])
        if len(raw) - body_start < count * dtype.itemsize:
            raise WalkOutputError(f"{path}: truncated vertex data")
        table = np.frombuffer(raw, dtype=dtype, count=count, offset=body_start)
        xyz = np.column_stack([table["x"], table["y"], table["z"]]).astype(np.float64)
    elif fmt == "ascii":
        lines = raw[body_start:].decode("ascii").split("\n")[:count]
        values = np.array([line.split()[: len(names)] for line in lines], dtype=float)
        columns = [names.index(axis) for axis in ("x", "y", "z")]
        xyz = values[:, columns].astype(np.float64)
    else:
        raise WalkOutputError(f"{path}: unsupported PLY format {fmt!r}")
    if not np.isfinite(xyz).all():
        raise WalkOutputError(f"{path}: non-finite vertex coordinates")
    xyz.setflags(write=False)
    return xyz


def _read_ledger(path: Path) -> tuple[CameraFrame, ...]:
    """Posed frames from ``ordo map``'s ledger.json; unposed frames are skipped.

    Uses depth-raster intrinsics with ``depth_size_px`` when present, else the
    image intrinsics with ``image_size_px``. Poses are optical camera-to-world.
    """
    top = _as_object(_load_json(path))
    if top is None:
        raise WalkOutputError(f"{path}: expected an object")
    items = _as_list(top.get("frames"))
    if items is None:
        raise WalkOutputError(f"{path}: missing frames list")
    summary = _as_object(top.get("summary"))
    if summary is not None and "reference_view" in summary:
        return _read_sfm_ledger(path, top, items, view=summary["reference_view"])
    frames: list[CameraFrame] = []
    for index, item in enumerate(items):
        context = f"{path}: frame {index}"
        raw = _as_object(item)
        if raw is None:
            raise WalkOutputError(f"{context}: expected an object")
        pose = _as_object(raw.get("pose"))
        if pose is None:
            continue
        frame_id = _frame_id(raw.get("frame_id"), context=context)
        size = _as_list(top.get("depth_size_px"))
        k = _as_object(raw.get("intrinsics_depth_px"))
        if k is None or size is None:
            size = _as_list(top.get("image_size_px"))
            k = _as_object(raw.get("intrinsics_image_px"))
        if k is None or size is None or len(size) != 2:
            raise WalkOutputError(f"{context} ({frame_id}): missing intrinsics")
        intrinsics: dict[str, object] = {**k, "width": size[0], "height": size[1]}
        frames.append(
            CameraFrame(
                frame_id=frame_id,
                camera_to_world=_pose(pose, context=f"{context} ({frame_id})"),
                camera=_camera(intrinsics, context=f"{context} ({frame_id})"),
            )
        )
    return tuple(frames)


def _read_sfm_ledger(
    path: Path, top: dict[str, object], items: list[object], *, view: object
) -> tuple[CameraFrame, ...]:
    """Posed frames of the reference view from ``ordo sfm``'s ledger.json.

    The view's fisheye focal length and centre are used as a pinhole camera.
    A pinhole sees less of a fisheye frame than the lens does, so visibility
    is under-counted and change detection claims fewer removals.
    """
    if not isinstance(view, str):
        raise WalkOutputError(f"{path}: summary.reference_view must be a string")
    cameras = _as_object(top.get("intrinsics"))
    entry = _as_object(cameras.get(view)) if cameras is not None else None
    params = _as_list(entry.get("params")) if entry is not None else None
    size = _as_list(entry.get("size_px")) if entry is not None else None
    if params is None or len(params) < 4 or size is None or len(size) != 2:
        raise WalkOutputError(f"{path}: missing intrinsics for view {view!r}")
    camera = _camera(
        dict(
            zip(
                ("fx", "fy", "cx", "cy", "width", "height"),
                [*params[:4], *size],
                strict=True,
            )
        ),
        context=f"{path} view {view}",
    )
    frames: list[CameraFrame] = []
    for index, item in enumerate(items):
        context = f"{path}: frame {index}"
        raw = _as_object(item)
        if raw is None:
            raise WalkOutputError(f"{context}: expected an object")
        views = _as_object(raw.get("views"))
        record = _as_object(views.get(view)) if views is not None else None
        pose = _as_object(record.get("pose")) if record is not None else None
        if pose is None:
            continue
        frame_id = _frame_id(raw.get("frame_id"), context=context)
        frames.append(
            CameraFrame(
                frame_id=frame_id,
                camera_to_world=_pose(pose, context=f"{context} ({frame_id})"),
                camera=camera,
            )
        )
    return tuple(frames)


def _read_trajectory(directory: Path) -> tuple[tuple[CameraFrame, ...], bool]:
    ledger_path = directory / "ledger.json"
    json_path = directory / "trajectory.json"
    csv_path = directory / "trajectory.csv"
    # ordo map's trajectory.csv carries positions only; its ledger has poses.
    if ledger_path.is_file():
        return _read_ledger(ledger_path), False
    if json_path.is_file():
        data = _load_json(json_path)
        shared: object = None
        top = _as_object(data)
        if top is not None:
            shared = top.get("intrinsics")
            data = _first(
                top, ("frames", "poses", "trajectory"), path=json_path, what="frames"
            )
        items = _as_list(data)
        if items is None:
            raise WalkOutputError(f"{json_path}: expected a list of frames")
        frames: list[CameraFrame] = []
        defaulted = False
        for index, item in enumerate(items):
            context = f"{json_path}: frame {index}"
            raw = _as_object(item)
            if raw is None:
                raise WalkOutputError(f"{context}: expected an object")
            frame_id = _frame_id(
                _first(raw, ("frame_id", "frame", "id"), path=context), context=context
            )
            intrinsics = raw.get("intrinsics", shared)
            camera = _camera(intrinsics, context=context)
            defaulted |= intrinsics is None
            frames.append(
                CameraFrame(
                    frame_id=frame_id,
                    camera_to_world=_pose(raw, context=f"{context} ({frame_id})"),
                    camera=camera,
                )
            )
        return tuple(frames), defaulted
    if csv_path.is_file():
        return _read_trajectory_csv(csv_path), True
    raise WalkOutputError(f"{directory}: missing trajectory.json or trajectory.csv")


def _read_trajectory_csv(path: Path) -> tuple[CameraFrame, ...]:
    frames: list[CameraFrame] = []
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, skipinitialspace=True)
            for row in reader:
                context = f"{path}:{reader.line_num}"
                frame = row.get("frame_id") or row.get("frame")
                if frame is None:
                    raise WalkOutputError(f"{context}: missing frame_id")
                pose: dict[str, object] = {key: row[key] for key in row if key}
                frames.append(
                    CameraFrame(
                        frame_id=_frame_id(frame, context=context),
                        camera_to_world=_pose(pose, context=context),
                        camera=_camera(None, context=context),
                    )
                )
    except (OSError, csv.Error) as exc:
        raise WalkOutputError(f"{path}: {exc}") from exc
    return tuple(frames)


def _pose(raw: dict[str, object], *, context: str) -> NDArray[np.float64]:
    matrix = np.eye(4)
    if "camera_to_world" in raw:
        value = raw["camera_to_world"]
        nested = _as_object(value)
        if nested is not None:
            return _pose(nested, context=context)
        matrix = _matrix(value, rows=4, context=context)
        if not np.allclose(matrix[3], (0, 0, 0, 1)):
            raise WalkOutputError(
                f"{context}: camera_to_world last row must be 0 0 0 1"
            )
    elif "rotation" in raw:
        matrix[:3, :3] = _matrix(raw["rotation"], rows=3, context=context)
        matrix[:3, 3] = _vector(
            _first(raw, ("translation_m", "translation"), path=context),
            context=context,
        )
    else:
        position = next(
            (raw[k] for k in ("translation_m", "position_m", "position") if k in raw),
            None,
        )
        if position is None:
            position = [raw.get(axis) for axis in ("x", "y", "z")]
        quaternion = raw.get("quaternion_xyzw")
        if quaternion is None:
            quaternion = [raw.get(axis) for axis in ("qx", "qy", "qz", "qw")]
        matrix[:3, 3] = _vector(position, context=context)
        matrix[:3, :3] = _quaternion_matrix(quaternion, context=context)
    rotation = matrix[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3) or (
        np.linalg.det(rotation) < 0
    ):
        raise WalkOutputError(f"{context}: rotation is not a proper rotation")
    matrix.setflags(write=False)
    return matrix


def _quaternion_matrix(value: object, *, context: str) -> NDArray[np.float64]:
    items = _as_list(value)
    if items is None or len(items) != 4:
        raise WalkOutputError(f"{context}: expected quaternion qx, qy, qz, qw")
    a, b, c, d = (_number(v, context=context) for v in items)
    length = math.hypot(a, b, c, d)
    if abs(length - 1.0) > 1e-3:
        raise WalkOutputError(f"{context}: expected a unit quaternion")
    a, b, c, d = a / length, b / length, c / length, d / length
    return np.array(
        [
            [1 - 2 * (b * b + c * c), 2 * (a * b - c * d), 2 * (a * c + b * d)],
            [2 * (a * b + c * d), 1 - 2 * (a * a + c * c), 2 * (b * c - a * d)],
            [2 * (a * c - b * d), 2 * (b * c + a * d), 1 - 2 * (a * a + b * b)],
        ]
    )


def _camera(value: object, *, context: str) -> PinholeCamera:
    if value is None:
        fx, fy, cx, cy, width, height = _DEFAULT_INTRINSICS
        return PinholeCamera(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
    table = _as_object(value)
    if table is None:
        raise WalkOutputError(f"{context}: intrinsics must be an object")
    fields = {
        key: _number(table.get(key), context=f"{context} intrinsics {key}")
        for key in ("fx", "fy", "cx", "cy", "width", "height")
    }
    if min(fields.values()) <= 0:
        raise WalkOutputError(f"{context}: intrinsics must be positive")
    return PinholeCamera(
        fx=fields["fx"],
        fy=fields["fy"],
        cx=fields["cx"],
        cy=fields["cy"],
        width=int(fields["width"]),
        height=int(fields["height"]),
    )


def _half_extent(raw: dict[str, object], *, context: str) -> float:
    box = _as_object(next((raw[k] for k in ("aabb_m", "aabb") if k in raw), None))
    if box is not None:
        low = box.get("min", box.get("min_m"))
        high = box.get("max", box.get("max_m"))
    else:
        low, high = raw.get("aabb_min_m"), raw.get("aabb_max_m")
    if low is None or high is None:
        return 0.0
    span = np.subtract(
        _vector(high, context=f"{context} aabb"),
        _vector(low, context=f"{context} aabb"),
    )
    if (span < 0).any():
        raise WalkOutputError(f"{context}: aabb max is below min")
    return float(np.linalg.norm(span) / 2)


def _evidence_path(item: object, *, context: str) -> str:
    table = _as_object(item)
    if table is not None:
        item = table.get("path", table.get("image"))
    if not isinstance(item, str) or not item:
        raise WalkOutputError(f"{context}: evidence entries must be paths")
    return item


def _frame_id(value: object, *, context: str) -> FrameId:
    table = _as_object(value)
    if table is not None:
        value = table.get("frame_id")
    if isinstance(value, bool):
        raise WalkOutputError(f"{context}: invalid frame id {value!r}")
    if isinstance(value, int):
        return f"{value:06d}"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise WalkOutputError(f"{context}: invalid frame id {value!r}")


def _list(raw: dict[str, object], keys: tuple[str, ...]) -> list[object]:
    value: object = next((raw[k] for k in keys if k in raw), None)
    return _as_list(value) or []


def _first(
    raw: dict[str, object],
    keys: tuple[str, ...],
    *,
    path: object,
    what: str = "field",
) -> object:
    for key in keys:
        if key in raw:
            return raw[key]
    raise WalkOutputError(f"{path}: missing {what} (one of {', '.join(keys)})")


def _number(value: object, *, context: str) -> float:
    if isinstance(value, bool):
        raise WalkOutputError(f"{context}: expected a number")
    try:
        if not isinstance(value, (int, float, str)):
            raise TypeError(type(value).__name__)
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise WalkOutputError(f"{context}: expected a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise WalkOutputError(f"{context}: expected a finite number")
    return number


def _vector(value: object, *, context: str) -> tuple[float, float, float]:
    items = _as_list(value)
    if items is None or len(items) != 3:
        raise WalkOutputError(f"{context}: expected an XYZ triple in metres")
    x, y, z = (_number(v, context=context) for v in items)
    return (x, y, z)


def _matrix(value: object, *, rows: int, context: str) -> NDArray[np.float64]:
    items = _as_list(value)
    if items is None or len(items) != rows:
        raise WalkOutputError(f"{context}: expected a {rows}x{rows} matrix")
    out = np.empty((rows, rows))
    for i, item in enumerate(items):
        row = _as_list(item)
        if row is None or len(row) != rows:
            raise WalkOutputError(f"{context}: expected a {rows}x{rows} matrix")
        out[i] = [_number(v, context=context) for v in row]
    return out


def _load_json(path: Path) -> object:
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WalkOutputError(f"{path}: {exc}") from exc
    return data


def _as_object(value: object) -> dict[str, object] | None:
    """Narrow decoded JSON to an object with string keys, else None."""
    if not isinstance(value, dict):
        return None
    return {str(k): v for k, v in cast(dict[object, object], value).items()}


def _as_list(value: object) -> list[object] | None:
    """Narrow decoded JSON to a list of unknown values, else None."""
    if not isinstance(value, (list, tuple)):
        return None
    return list(cast(list[object], value))
