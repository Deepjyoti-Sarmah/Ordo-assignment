"""Validated observations from the shared-intrinsics Stray Scanner export.

Both the legacy nine-column odometry layout and the current layout with
trailing per-frame intrinsics are accepted; the shared ``camera_matrix.csv``
remains the calibration source for both.
"""

import csv
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, PngImagePlugin

# Legacy K is in the landscape ARKit image domain, not the depth domain.
_CALIBRATION_WIDTH = 1920
_CALIBRATION_HEIGHT = 1440
CALIBRATION_SIZE = (_CALIBRATION_WIDTH, _CALIBRATION_HEIGHT)
# Optional {"width": W, "height": H} written by converters for other domains.
CALIBRATION_SIZE_FILE = "calibration_size.json"
_POSE_HEADER = ["timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw"]
# Current app: per-frame RGB-domain intrinsics follow the legacy columns. They
# are not used yet; the shared matrix is still written for compatibility.
_CURRENT_POSE_HEADER = [
    *_POSE_HEADER,
    "fx",
    "fy",
    "cx",
    "cy",
    "distortion_center_x",
    "distortion_center_y",
]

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


class CaptureError(ValueError):
    """A required export record was missing, malformed, or unreadable."""


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraTrack:
    """Validated poses and shared calibration, without opening depth or RGB.

    ``calibration`` is in the ``calibration_size`` (width, height) image
    domain: 1920×1440 for Stray Scanner, or the value recorded in
    ``calibration_size.json`` by a converter. ``poses`` maps frame IDs to
    optical camera-to-world transforms; iterate ``sorted(poses)`` for order.
    """

    calibration: CameraIntrinsics
    calibration_size: tuple[int, int]
    poses: Mapping[FrameId, CameraToWorld]

    def intrinsics_for(self, *, width: int, height: int) -> CameraIntrinsics:
        """Rescale the calibration to a raster with the same field of view."""
        return _scale_intrinsics(
            self.calibration, size=self.calibration_size, width=width, height=height
        )


def read_camera_track(directory: Path) -> CameraTrack:
    """Read calibration and ``odometry.csv``; raise CaptureError if invalid."""
    return CameraTrack(
        calibration=_read_calibration(directory / "camera_matrix.csv"),
        calibration_size=_read_calibration_size(directory),
        poses=_read_poses(directory / "odometry.csv"),
    )


def _scale_intrinsics(
    calibration: CameraIntrinsics, *, size: tuple[int, int], width: int, height: int
) -> CameraIntrinsics:
    sx, sy = width / size[0], height / size[1]
    return CameraIntrinsics(
        fx=calibration.fx * sx,
        fy=calibration.fy * sy,
        cx=calibration.cx * sx,
        cy=calibration.cy * sy,
    )


def _read_calibration_size(directory: Path) -> tuple[int, int]:
    # Stray Scanner records no image domain; converted exports state theirs.
    path = directory / CALIBRATION_SIZE_FILE
    if not path.exists():
        return CALIBRATION_SIZE
    try:
        record: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("expected an object")
        fields = cast(dict[object, object], record)  # narrowed by isinstance
        width, height = fields.get("width"), fields.get("height")
        if not isinstance(width, int) or not isinstance(height, int):
            raise ValueError("expected integer width and height")
        if width <= 0 or height <= 0:
            raise ValueError("expected positive width and height")
    except (OSError, ValueError) as exc:
        raise CaptureError(f"{path}: invalid calibration size: {exc}") from exc
    return (width, height)


def write_pose_subset(
    directory: Path, *, frame_ids: set[FrameId], output: Path
) -> None:
    """Copy ``odometry.csv`` rows for ``frame_ids`` verbatim, header included.

    Keeps the source column layout so a derived export reads like the source.
    Raises CaptureError if a requested frame has no pose row.
    """
    source = directory / "odometry.csv"
    poses = _read_poses(source)
    missing = sorted(frame_ids - poses.keys())
    if missing:
        raise CaptureError(f"{source}: missing pose rows for frames {missing[:5]}")
    try:
        lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError as exc:
        raise CaptureError(f"{source}: {exc}") from exc
    kept = [lines[0]] + [
        line
        for line in lines[1:]
        if line.strip() and line.split(",")[1].strip() in frame_ids
    ]
    output.write_text("".join(kept), encoding="utf-8")


def read_capture(directory: Path) -> Iterator[DepthObservation]:
    """Yield one owned raster at a time, sorted by original decimal frame ID.

    Index CSV poses and depth PNG paths before decoding any depth. Validate the
    full input as the iterator is exhausted; CaptureError names bad records.
    The single shared calibration must refer to a 1920×1440 image (or the
    size in ``calibration_size.json``) with the same field of view as the
    depth raster. No RGB files are opened.
    """
    track = read_camera_track(directory)
    pose_path = directory / "odometry.csv"
    poses = track.poses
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
        yield DepthObservation(
            frame_id=frame_id,
            depth_m=depth_m,
            intrinsics=track.intrinsics_for(width=width, height=height),
            camera_to_world=pose,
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


def _read_poses(path: Path) -> dict[FrameId, CameraToWorld]:
    context = str(path)
    poses: dict[FrameId, CameraToWorld] = {}
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream, skipinitialspace=True, strict=True)
            header = next(reader, None)
            if header is None or header not in (_POSE_HEADER, _CURRENT_POSE_HEADER):
                raise ValueError(
                    "expected timestamp, frame, x, y, z, qx, qy, qz, qw header,"
                    " optionally followed by fx, fy, cx, cy, distortion centre"
                )
            for row in reader:
                frame = row[1] if len(row) > 1 else "<unknown>"
                context = f"{path}:{reader.line_num}: frame {frame}"
                frame_id = _frame_id(frame, context=context)
                if len(row) != len(header):
                    raise ValueError(f"expected {len(header)} pose CSV fields")
                if frame_id in poses:
                    raise ValueError("duplicate pose")
                timestamp, x, y, z, qx, qy, qz, qw = [
                    float(value) for value in row[:1] + row[2:9]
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
    return poses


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
