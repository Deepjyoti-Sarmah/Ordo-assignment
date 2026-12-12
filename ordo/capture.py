"""Validated observations from the legacy shared-intrinsics Stray Scanner export."""

import csv
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, PngImagePlugin

# Legacy K is in the landscape ARKit image domain, not the depth domain.
_CALIBRATION_WIDTH = 1920
_CALIBRATION_HEIGHT = 1440
_POSE_HEADER = ["timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw"]

type FrameId = str
type Vector3 = tuple[float, float, float]
type Matrix3 = tuple[Vector3, Vector3, Vector3]


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraIntrinsics:
    """Pinhole intrinsics in depth-raster pixels (u right, v down)."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraToWorld:
    """Export optical camera to native capture world: rotation then metre translation."""

    rotation: Matrix3
    translation_m: Vector3


@dataclass(frozen=True, slots=True, kw_only=True)
class DepthObservation:
    """A frame's finite nonnegative axial depth in metres; zero denotes no return.

    The adapter owns each 2-D float64 raster and exposes it read-only. Callers
    constructing a record directly must uphold the same validated invariants.
    """

    frame_id: FrameId
    depth_m: NDArray[np.float64]
    intrinsics: CameraIntrinsics
    camera_to_world: CameraToWorld
    # Odometry clock seconds; None only for records built without a pose CSV.
    timestamp_s: float | None = None


class CaptureError(ValueError):
    """A required export record was missing, malformed, or unreadable."""


def read_capture(directory: Path) -> Iterator[DepthObservation]:
    """Yield one owned raster at a time, sorted by original decimal frame ID.

    Index CSV poses and depth PNG paths before decoding any depth. Validate the
    full input as the iterator is exhausted; CaptureError names bad records.
    The single shared calibration must refer to a 1920×1440 image with the
    same field of view as the depth raster. No RGB files are opened.
    """
    calibration = _read_calibration(directory / "camera_matrix.csv")
    pose_path = directory / "odometry.csv"
    poses, timestamps = _read_poses(pose_path)
    depth_path = directory / "depth"
    try:
        images = sorted(
            path for path in depth_path.iterdir() if path.suffix.lower() == ".png"
        )
    except OSError as exc:
        raise CaptureError(f"{depth_path}: {exc}") from exc

    depth_files: dict[FrameId, Path] = {}
    for path in images:
        frame_id = _frame_id(path.stem, context=str(path))
        if frame_id in depth_files:
            raise CaptureError(
                f"{path}: duplicate depth frame {frame_id} (also {depth_files[frame_id]})"
            )
        if frame_id not in poses:
            raise CaptureError(
                f"{pose_path}: missing pose for frame {frame_id} ({path})"
            )
        depth_files[frame_id] = path
    raster_size: tuple[int, int] | None = None
    for frame_id, pose in sorted(poses.items()):
        if frame_id not in depth_files:
            raise CaptureError(
                f"{depth_path / (frame_id + '.png')}: missing depth for frame {frame_id}"
            )
        path = depth_files[frame_id]
        depth_m = _read_depth(path, frame_id=frame_id)
        height, width = depth_m.shape
        if raster_size is None:
            raster_size = (width, height)
        if (width, height) != raster_size:
            raise CaptureError(
                f"{path}: frame {frame_id}: inconsistent depth raster; expected {raster_size}"
            )
        sx, sy = width / _CALIBRATION_WIDTH, height / _CALIBRATION_HEIGHT
        yield DepthObservation(
            frame_id=frame_id,
            depth_m=depth_m,
            intrinsics=CameraIntrinsics(
                fx=calibration.fx * sx,
                fy=calibration.fy * sy,
                cx=calibration.cx * sx,
                cy=calibration.cy * sy,
            ),
            camera_to_world=pose,
            timestamp_s=timestamps[frame_id],
        )


def _read_calibration(path: Path) -> CameraIntrinsics:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream, strict=True))
        if len(rows) != 3 or any(len(row) != 3 for row in rows):
            raise ValueError("expected a 3×3 camera matrix")
        (fx, skew, cx), (below, fy, cy), bottom = [
            [float(value) for value in row] for row in rows
        ]
        if (
            not all(math.isfinite(value) for value in (fx, fy, cx, cy))
            or min(fx, fy) <= 0
        ):
            raise ValueError("expected finite intrinsics and positive focal lengths")
        if skew != 0 or below != 0 or bottom != [0, 0, 1]:
            raise ValueError("expected zero skew and last row [0,0,1]")
    except (OSError, ValueError, csv.Error) as exc:
        raise CaptureError(f"{path}: invalid shared calibration: {exc}") from exc
    return CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy)


def _frame_id(value: str, *, context: str) -> FrameId:
    if len(value) != 6 or not value.isascii() or not value.isdecimal():
        raise CaptureError(
            f"{context}: invalid frame ID {value!r}; expected six decimal digits"
        )
    return value


def _read_poses(
    path: Path,
) -> tuple[dict[FrameId, CameraToWorld], dict[FrameId, float]]:
    context = str(path)
    poses: dict[FrameId, CameraToWorld] = {}
    timestamps: dict[FrameId, float] = {}
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream, skipinitialspace=True, strict=True)
            if next(reader, None) != _POSE_HEADER:
                raise ValueError(
                    "expected legacy timestamp, frame, x, y, z, qx, qy, qz, qw header"
                )
            for row in reader:
                frame = row[1] if len(row) > 1 else "<unknown>"
                context = f"{path}:{reader.line_num}: frame {frame}"
                frame_id = _frame_id(frame, context=context)
                if len(row) != len(_POSE_HEADER):
                    raise ValueError("expected nine pose CSV fields")
                if frame_id in poses:
                    raise ValueError("duplicate pose")
                timestamp, x, y, z, qx, qy, qz, qw = [
                    float(value) for value in row[:1] + row[2:]
                ]
                if not all(
                    math.isfinite(value)
                    for value in (timestamp, x, y, z, qx, qy, qz, qw)
                ):
                    raise ValueError(
                        "expected finite timestamp, translation and quaternion"
                    )
                length = math.hypot(qx, qy, qz, qw)
                if abs(length - 1.0) > 1e-3:
                    raise ValueError("expected a unit quaternion (qx,qy,qz,qw)")
                # Remove export rounding, not a rotation fit.
                a, b, c, d = qx / length, qy / length, qz / length, qw / length
                timestamps[frame_id] = timestamp
                poses[frame_id] = CameraToWorld(
                    rotation=(
                        (
                            1 - 2 * (b * b + c * c),
                            2 * (a * b - c * d),
                            2 * (a * c + b * d),
                        ),
                        (
                            2 * (a * b + c * d),
                            1 - 2 * (a * a + c * c),
                            2 * (b * c - a * d),
                        ),
                        (
                            2 * (a * c - b * d),
                            2 * (b * c + a * d),
                            1 - 2 * (a * a + b * b),
                        ),
                    ),
                    translation_m=(x, y, z),
                )
    except CaptureError:
        raise
    except (OSError, ValueError, csv.Error) as exc:
        raise CaptureError(f"{context}: {exc}") from exc
    if not poses:
        raise CaptureError(f"{path}: no pose records")
    return poses, timestamps


def _read_depth(path: Path, *, frame_id: FrameId) -> NDArray[np.float64]:
    try:
        with path.open("rb") as stream:
            with Image.open(stream, formats=("PNG",)) as image:
                if (
                    not isinstance(image, PngImagePlugin.PngImageFile)
                    or image.mode != "I;16"
                    or image.n_frames != 1
                ):
                    raise ValueError("expected a single 16-bit grayscale PNG")
                image.verify()
            stream.seek(0)
            with Image.open(stream, formats=("PNG",)) as image:
                depth_m = np.array(image, dtype=np.float64) / 1000.0
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise CaptureError(
            f"{path}: frame {frame_id}: invalid depth PNG: {exc}"
        ) from exc
    depth_m.setflags(write=False)
    return depth_m
