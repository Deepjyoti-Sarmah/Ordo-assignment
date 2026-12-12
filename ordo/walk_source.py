"""Poses, cameras and 3D points from an `ordo sfm` walk output, for `ordo objects`.

Input layout (one walk directory, `ordo map` conventions as written by
`ordo sfm`): ``ledger.json`` with

- ``intrinsics[view] = {model, size_px: [w, h], params}``. OPENCV_FISHEYE
  params are fx, fy, cx, cy, k1..k4 (equidistant model with polynomial
  distortion); PINHOLE is fx, fy, cx, cy; SIMPLE_PINHOLE is f, cx, cy.
- ``frames[] = {frame_id, timestamp_s, views: {view: {image, pose}}}`` where
  ``pose.camera_to_world`` is a row-major 4x4 (world = T @ camera, optical
  axes +X right, +Y down, +Z forward) or null when the image is unregistered.
- ``summary.reference_view`` (``mono`` or ``left``) and ``world`` text that
  names the up axis and units (``units m`` or ``units sfm``).

and ``cloud.ply`` (binary little-endian vertices with float x, y, z) in the
same world frame. Image names resolve under a separate images root (the SfM
work directory), because raw frames are never copied into the output.

Depth for a detection comes from those 3D points, not a depth raster: points
are projected into the frame through the camera's own (fisheye) model, a
coarse z-buffer keeps the nearest point per cell so surfaces hidden behind
the object do not count, and points landing on the detection mask are kept.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from ordo.capture import CameraToWorld
from ordo.objects import Detection, Localization, Vector3


class WalkError(ValueError):
    """The walk output is missing, malformed, or uses an unsupported camera."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Camera:
    """A COLMAP camera model on a (width, height) raster; pixel centres are integers."""

    model: str
    width: int
    height: int
    params: tuple[float, ...]

    def project(
        self, xyz_cam: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Project (N, 3) optical-frame points to (N, 2) pixels; also an in-front mask.

        Points with z <= 0 get NaN pixels. OPENCV_FISHEYE follows OpenCV:
        theta = atan(r), theta_d = theta (1 + k1 theta^2 + ... + k4 theta^8),
        u = fx * theta_d / r * x + cx.
        """
        x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
        front = z > 1e-9
        safe_z = np.where(front, z, 1.0)
        a, b = x / safe_z, y / safe_z
        match self.model:
            case "OPENCV_FISHEYE":
                fx, fy, cx, cy, k1, k2, k3, k4 = self.params
                r = np.hypot(a, b)
                theta = np.arctan(r)
                t2 = theta * theta
                theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
                factor = np.where(r > 1e-12, theta_d / np.where(r > 1e-12, r, 1.0), 1.0)
                u, v = fx * factor * a + cx, fy * factor * b + cy
            case "PINHOLE":
                fx, fy, cx, cy = self.params
                u, v = fx * a + cx, fy * b + cy
            case "SIMPLE_PINHOLE":
                f, cx, cy = self.params
                u, v = f * a + cx, f * b + cy
            case _:
                raise WalkError(f"unsupported camera model {self.model}")
        uv = np.column_stack((u, v))
        uv[~front] = np.nan
        return uv, front


@dataclass(frozen=True, slots=True, kw_only=True)
class WalkFrame:
    frame_id: int
    timestamp_s: float | None
    image: Path
    camera: Camera
    camera_to_world: NDArray[np.float64]
    """4x4, world = T @ camera; read-only."""

    def pose(self) -> CameraToWorld:
        r = self.camera_to_world[:3, :3]
        rotation = cast(
            tuple[Vector3, Vector3, Vector3],
            tuple(tuple(float(v) for v in row) for row in r),
        )
        t = self.camera_to_world[:3, 3]
        return CameraToWorld(
            rotation=rotation, translation_m=(float(t[0]), float(t[1]), float(t[2]))
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Walk:
    name: str
    view: str
    frames: tuple[WalkFrame, ...]
    """Registered frames of ``view``, by frame ID; unregistered ones are counted only."""
    unregistered: int
    cloud_xyz: NDArray[np.float64]
    """(N, 3) world points, read-only."""
    world_up: Vector3
    metric: bool
    world: str


def read_walk(directory: Path, *, images_root: Path, view: str | None = None) -> Walk:
    """Read ledger.json and cloud.ply; image files are checked, not decoded."""
    ledger_path = directory / "ledger.json"
    try:
        ledger: object = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WalkError(f"{ledger_path}: {exc}") from exc
    root = _dict(ledger, str(ledger_path))
    summary = _dict(root.get("summary", {}), "summary")
    chosen = view or summary.get("reference_view")
    if not isinstance(chosen, str):
        raise WalkError(f"{ledger_path}: no view given and no summary.reference_view")
    intrinsics = _dict(root.get("intrinsics"), "intrinsics")
    camera = _camera(intrinsics.get(chosen), f"intrinsics.{chosen}")
    world = str(root.get("world", ""))
    frames: list[WalkFrame] = []
    unregistered = 0
    raw_frames = root.get("frames")
    if not isinstance(raw_frames, list):
        raise WalkError(f"{ledger_path}: frames must be a list")
    for i, raw in enumerate(cast(list[object], raw_frames)):
        where = f"frames[{i}]"
        record = _dict(raw, where)
        views = _dict(record.get("views"), f"{where}.views")
        if chosen not in views:
            continue
        entry = _dict(views[chosen], f"{where}.views.{chosen}")
        pose = entry.get("pose")
        if pose is None:
            unregistered += 1
            continue
        matrix = np.asarray(
            _dict(pose, f"{where}.pose").get("camera_to_world"), dtype=np.float64
        )
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise WalkError(
                f"{ledger_path}: {where}: camera_to_world must be finite 4x4"
            )
        matrix.setflags(write=False)
        frame_id, image = record.get("frame_id"), entry.get("image")
        timestamp = record.get("timestamp_s")
        if type(frame_id) is not int or not isinstance(image, str):
            raise WalkError(f"{ledger_path}: {where}: needs integer frame_id and image")
        path = images_root / image
        if ".." in Path(image).parts or not path.is_file():
            raise WalkError(f"{path}: {where}: image missing or outside images root")
        frames.append(
            WalkFrame(
                frame_id=frame_id,
                timestamp_s=float(timestamp)
                if isinstance(timestamp, int | float)
                else None,
                image=path,
                camera=camera,
                camera_to_world=matrix,
            )
        )
    frames.sort(key=lambda f: f.frame_id)
    up = _world_up(world)
    metric = re.search(r"units (m|metres|meters)\b", world) is not None
    return Walk(
        name=directory.name,
        view=chosen,
        frames=tuple(frames),
        unregistered=unregistered,
        cloud_xyz=read_ply_xyz(directory / "cloud.ply"),
        world_up=up,
        metric=metric,
        world=world,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class VisiblePoints:
    """Nearest cloud point per z-buffer cell in one frame."""

    u: NDArray[np.intp]
    v: NDArray[np.intp]
    depth: NDArray[np.float64]
    world: NDArray[np.float64]


def visible_points(
    frame: WalkFrame,
    cloud_xyz: NDArray[np.float64],
    *,
    cell_px: int = 4,
    depth_tolerance: float = 0.05,
) -> VisiblePoints:
    """Project the cloud into ``frame``; keep points near each cell's nearest depth.

    ``depth`` is the optical-axis z in world units. A coarse z-buffer stands
    in for a visibility test: a sparse or dense cloud has no surfaces, so
    points more than ``depth_tolerance`` (relative) behind the nearest point
    in their cell are treated as hidden. Surface density is preserved.
    """
    rotation = frame.camera_to_world[:3, :3]
    translation = frame.camera_to_world[:3, 3]
    cam = (cloud_xyz - translation) @ rotation
    uv, front = frame.camera.project(cam)
    camera = frame.camera
    inside = (
        front
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    index = np.nonzero(inside)[0]
    u = uv[index, 0].astype(np.intp)
    v = uv[index, 1].astype(np.intp)
    z = cam[index, 2]
    cells = (v // cell_px) * (camera.width // cell_px + 1) + (u // cell_px)
    nearest = np.full(int(cells.max()) + 1 if len(cells) else 0, np.inf)
    np.minimum.at(nearest, cells, z)
    keep = z <= nearest[cells] * (1.0 + depth_tolerance)
    return VisiblePoints(
        u=u[keep], v=v[keep], depth=z[keep], world=cloud_xyz[index[keep]]
    )


def localize_from_points(
    detection: Detection, points: VisiblePoints, *, min_points: int
) -> Localization | None:
    """Robust world summary of the visible points on the detection's mask.

    Depths beyond 3 scaled MADs (at least 5% of the median depth, a
    scale-free floor) from the median are dropped as background.
    """
    if detection.mask is not None:
        mask = detection.mask
        on = mask[
            np.clip(points.v, 0, mask.shape[0] - 1),
            np.clip(points.u, 0, mask.shape[1] - 1),
        ]
    else:
        left, top, right, bottom = detection.box_px
        on = (
            (points.u >= left)
            & (points.u < right)
            & (points.v >= top)
            & (points.v < bottom)
        )
    depth = points.depth[on]
    if depth.size < min_points:
        return None
    median = float(np.median(depth))
    mad = float(np.median(np.abs(depth - median))) * 1.4826
    keep = np.abs(depth - median) <= max(0.05 * median, 3.0 * mad)
    world = points.world[on][keep]
    if len(world) < min_points:
        return None
    centroid = np.median(world, axis=0)
    low, high = np.percentile(world, [5, 95], axis=0)
    return Localization(
        centroid_m=_vec(centroid),
        aabb_min_m=_vec(low),
        aabb_max_m=_vec(high),
        point_count=len(world),
        median_depth_m=median,
    )


def read_ply_xyz(path: Path) -> NDArray[np.float64]:
    """x, y, z of every vertex of a binary little-endian or ASCII PLY (read-only)."""
    sizes = {
        "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
        "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2",
        "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    }  # fmt: skip
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise WalkError(f"{path}: {exc}") from exc
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply\n") or end < 0:
        raise WalkError(f"{path}: not a PLY file")
    header = data[:end].decode("ascii", errors="replace").splitlines()
    body = data[end + len("end_header\n") :]
    count = 0
    fields: list[tuple[str, str]] = []
    in_vertex = False
    for line in header:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            count, in_vertex = int(parts[2]), True
        elif parts and parts[0] == "element":
            in_vertex = False
        elif in_vertex and parts[:1] == ["property"] and len(parts) == 3:
            if parts[1] not in sizes:
                raise WalkError(f"{path}: unsupported property type {parts[1]}")
            fields.append((parts[2], sizes[parts[1]]))
    if not {"x", "y", "z"} <= {name for name, _ in fields}:
        raise WalkError(f"{path}: vertices need x, y, z")
    if "format ascii 1.0" in header:
        rows = np.loadtxt(body.decode("ascii").splitlines()[:count], ndmin=2)
        names = [name for name, _ in fields]
        xyz = rows[:, [names.index("x"), names.index("y"), names.index("z")]]
    elif "format binary_little_endian 1.0" in header:
        vertex = np.frombuffer(body, dtype=np.dtype(fields), count=count)
        xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]])
    else:
        raise WalkError(f"{path}: only ASCII or binary little-endian PLY")
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
    xyz.setflags(write=False)
    return xyz


def _camera(value: object, where: str) -> Camera:
    record = _dict(value, where)
    model, size, params = (
        record.get("model"),
        record.get("size_px"),
        record.get("params"),
    )
    if (
        not isinstance(model, str)
        or not isinstance(size, list)
        or not isinstance(params, list)
    ):
        raise WalkError(f"{where}: needs model, size_px and params")
    numbers = [float(p) for p in cast(list[float], params)]
    expected = {"OPENCV_FISHEYE": 8, "PINHOLE": 4, "SIMPLE_PINHOLE": 3}.get(model)
    if expected is None:
        raise WalkError(f"{where}: unsupported camera model {model}")
    if len(numbers) != expected or not all(math.isfinite(p) for p in numbers):
        raise WalkError(f"{where}: {model} needs {expected} finite params")
    width, height = (int(v) for v in cast(list[int], size))
    return Camera(model=model, width=width, height=height, params=tuple(numbers))


def _world_up(world: str) -> Vector3:
    match = re.search(r"\+([XYZ]) up", world)
    axis = match.group(1) if match else "Y"
    return cast(Vector3, tuple(1.0 if a == axis else 0.0 for a in "XYZ"))


def _dict(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise WalkError(f"{where}: expected an object")
    return cast(dict[str, object], value)


def _vec(values: NDArray[np.float64]) -> Vector3:
    return (float(values[0]), float(values[1]), float(values[2]))
