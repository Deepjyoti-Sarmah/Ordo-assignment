"""Validated observations from Stray Scanner exports (legacy and per-frame K).

Also reads Stray Scanner-layout exports written by converters, which may
declare their intrinsics' image domain in ``calibration_size.json``.
"""

import csv
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, PngImagePlugin

# Legacy K is in the landscape ARKit image domain, not the depth domain.
CALIBRATION_IMAGE_SIZE = (1920, 1440)
# Optional {"width": W, "height": H} written by converters for other domains.
CALIBRATION_SIZE_FILE = "calibration_size.json"
_POSE_HEADER = ["timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw"]
# The current app appends per-frame image-domain intrinsics and then
# distortion_center_x/y (15 columns); distortion is not applied here.
_INTRINSICS_HEADER = ["fx", "fy", "cx", "cy"]

type FrameId = str
type Vector3 = tuple[float, float, float]
type Matrix3 = tuple[Vector3, Vector3, Vector3]
type ExportFormat = Literal["legacy_shared_intrinsics", "per_frame_intrinsics"]


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraIntrinsics:
    """Pinhole intrinsics in raster pixels (u right, v down)."""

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
class PoseRecord:
    """One odometry row: capture-clock time and camera-to-world pose.

    `image_intrinsics` is the row's own K in calibration-image pixels for the
    per-frame export format, else None (the shared matrix applies).
    """

    frame_id: FrameId
    timestamp_s: float
    camera_to_world: CameraToWorld
    image_intrinsics: CameraIntrinsics | None


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraTrack:
    """Validated calibration and odometry; depth and RGB are not opened.

    `shared_calibration` and every `PoseRecord.image_intrinsics` refer to an
    image of `declared_calibration_size` (width, height) when the export
    states one in calibration_size.json. Otherwise no size is recorded:
    Stray Scanner implies 1920×1440 (`calibration_size`), and `ordo map`
    takes the rgb.mp4 stream size. Iterate `sorted(poses)` for source order.
    """

    directory: Path
    export_format: ExportFormat
    shared_calibration: CameraIntrinsics
    declared_calibration_size: tuple[int, int] | None
    poses: Mapping[FrameId, PoseRecord]

    @property
    def calibration_size(self) -> tuple[int, int]:
        """(width, height) K refers to: declared, else Stray Scanner's 1920×1440."""
        return self.declared_calibration_size or CALIBRATION_IMAGE_SIZE

    def intrinsics_for(self, *, width: int, height: int) -> CameraIntrinsics:
        """Shared K rescaled from `calibration_size` to a same-FOV raster.

        Capture-wide; per-frame K, when exported, is on each PoseRecord and is
        what `read_observation` uses.
        """
        return scale_intrinsics(
            self.shared_calibration,
            image_size=self.calibration_size,
            raster_size=(width, height),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureIndex:
    """Parsed metadata and file locations; no depth or confidence decoded yet.

    Frame IDs may be present in some sources and absent from others; the
    index records availability and leaves the policy to callers.
    """

    track: CameraTrack
    depth_paths: Mapping[FrameId, Path]
    confidence_paths: Mapping[FrameId, Path]

    @property
    def frame_ids(self) -> list[FrameId]:
        """Every frame ID seen in odometry or depth, in source-ID order."""
        return sorted(set(self.track.poses) | set(self.depth_paths))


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


def read_camera_track(directory: Path) -> CameraTrack:
    """Parse camera_matrix.csv, odometry.csv and optional calibration_size.json.

    Needs no depth/ directory. Raises CaptureError for malformed records.
    """
    export_format, poses = _read_poses(directory / "odometry.csv")
    return CameraTrack(
        directory=directory,
        export_format=export_format,
        shared_calibration=_read_calibration(directory / "camera_matrix.csv"),
        declared_calibration_size=_read_calibration_size(directory),
        poses=poses,
    )


def index_capture(directory: Path) -> CaptureIndex:
    """Read the camera track and list depth/confidence PNGs.

    Raises CaptureError for malformed or duplicate records or a missing
    depth/ directory. A frame missing from one source is not an error here.
    """
    return CaptureIndex(
        track=read_camera_track(directory),
        depth_paths=_list_frames(directory / "depth", required=True),
        confidence_paths=_list_frames(directory / "confidence", required=False),
    )


def read_observation(
    index: CaptureIndex,
    frame_id: FrameId,
    *,
    image_size: tuple[int, int] | None = None,
) -> DepthObservation:
    """Decode one frame's depth and scale its K from `image_size` to the depth raster.

    `image_size` is the (width, height) of the image domain K refers to and
    defaults to `index.track.calibration_size`. The depth raster is assumed
    to share its field of view, so (fx, cx) scale by width and (fy, cy) by
    height. The frame's own K is used when exported, else the shared K.
    Raises CaptureError if pose or depth is absent.
    """
    track = index.track
    pose = track.poses.get(frame_id)
    if pose is None:
        raise CaptureError(
            f"{track.directory / 'odometry.csv'}: missing pose for frame {frame_id}"
        )
    path = index.depth_paths.get(frame_id)
    if path is None:
        raise CaptureError(
            f"{track.directory / 'depth' / (frame_id + '.png')}: missing depth for frame {frame_id}"
        )
    depth_m = _read_depth(path, frame_id=frame_id)
    height, width = depth_m.shape
    return DepthObservation(
        frame_id=frame_id,
        depth_m=depth_m,
        intrinsics=scale_intrinsics(
            pose.image_intrinsics or track.shared_calibration,
            image_size=image_size or track.calibration_size,
            raster_size=(width, height),
        ),
        camera_to_world=pose.camera_to_world,
    )


def scale_intrinsics(
    k: CameraIntrinsics, *, image_size: tuple[int, int], raster_size: tuple[int, int]
) -> CameraIntrinsics:
    """Rescale image-domain K to a raster with the same field of view.

    Sizes are (width, height); (fx, cx) scale by width and (fy, cy) by height.
    """
    sx, sy = raster_size[0] / image_size[0], raster_size[1] / image_size[1]
    return CameraIntrinsics(fx=k.fx * sx, fy=k.fy * sy, cx=k.cx * sx, cy=k.cy * sy)


def read_confidence(
    index: CaptureIndex, frame_id: FrameId, *, shape: tuple[int, int]
) -> NDArray[np.uint8] | None:
    """Return the frame's ARKit confidence (0 low, 1 medium, 2 high), or None if absent.

    Raises CaptureError when the file is not an 8-bit PNG of `shape` (rows,
    cols) with values in {0, 1, 2}.
    """
    path = index.confidence_paths.get(frame_id)
    if path is None:
        return None
    try:
        with Image.open(path, formats=("PNG",)) as image:
            if image.mode != "L":
                raise ValueError("expected an 8-bit grayscale PNG")
            confidence = np.array(image, dtype=np.uint8)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise CaptureError(
            f"{path}: frame {frame_id}: invalid confidence PNG: {exc}"
        ) from exc
    if confidence.shape != shape:
        raise CaptureError(
            f"{path}: frame {frame_id}: confidence raster {confidence.shape} != depth {shape}"
        )
    if int(confidence.max(initial=0)) > 2:
        raise CaptureError(f"{path}: frame {frame_id}: confidence values exceed 2")
    confidence.setflags(write=False)
    return confidence


def read_capture(directory: Path) -> Iterator[DepthObservation]:
    """Yield one owned raster at a time, sorted by original decimal frame ID.

    Index CSV poses and depth PNG paths before decoding any depth. Validate the
    full input as the iterator is exhausted; CaptureError names bad records.
    Every depth frame needs a pose and vice versa. K refers to a 1920×1440
    image (or the size in calibration_size.json) with the same field of view
    as the depth raster. No RGB is opened.
    """
    index = index_capture(directory)
    poses = index.track.poses
    pose_path = directory / "odometry.csv"
    for frame_id, path in sorted(index.depth_paths.items()):
        if frame_id not in poses:
            raise CaptureError(
                f"{pose_path}: missing pose for frame {frame_id} ({path})"
            )
    raster_size: tuple[int, int] | None = None
    for frame_id in sorted(poses):
        observation = read_observation(index, frame_id)
        if raster_size is None:
            raster_size = observation.depth_m.shape
        if observation.depth_m.shape != raster_size:
            height, width = raster_size
            raise CaptureError(
                f"{index.depth_paths[frame_id]}: frame {frame_id}: inconsistent depth raster;"
                f" expected {(width, height)}"
            )
        yield observation


def write_pose_subset(
    directory: Path, *, frame_ids: set[FrameId], output: Path
) -> None:
    """Copy odometry.csv rows for `frame_ids` verbatim, header included.

    Keeps the source column layout so a derived export reads like the source.
    Raises CaptureError if odometry.csv is invalid or a requested frame has
    no pose row; `output` is overwritten.
    """
    source = directory / "odometry.csv"
    _, poses = _read_poses(source)
    missing = sorted(frame_ids - poses.keys())
    if missing:
        raise CaptureError(f"{source}: missing pose rows for frames {missing[:5]}")
    try:
        lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError as exc:
        raise CaptureError(f"{source}: {exc}") from exc
    # _read_poses validated every row, so field 1 is a six-digit frame ID.
    kept = [lines[0]] + [
        line
        for line in lines[1:]
        if line.strip() and line.split(",")[1].strip() in frame_ids
    ]
    output.write_text("".join(kept), encoding="utf-8")


def _read_calibration_size(directory: Path) -> tuple[int, int] | None:
    # Stray Scanner records no image domain; converted exports state theirs.
    path = directory / CALIBRATION_SIZE_FILE
    if not path.exists():
        return None
    try:
        record: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("expected an object")
        fields = cast(dict[object, object], record)  # narrowed by isinstance
        width, height = fields.get("width"), fields.get("height")
        if type(width) is not int or type(height) is not int:
            raise ValueError("expected integer width and height")
        if width <= 0 or height <= 0:
            raise ValueError("expected positive width and height")
    except (OSError, ValueError) as exc:
        raise CaptureError(f"{path}: invalid calibration size: {exc}") from exc
    return (width, height)


def _list_frames(directory: Path, *, required: bool) -> dict[FrameId, Path]:
    try:
        images = sorted(
            path for path in directory.iterdir() if path.suffix.lower() == ".png"
        )
    except FileNotFoundError as exc:
        if not required:
            return {}
        raise CaptureError(f"{directory}: {exc}") from exc
    except OSError as exc:
        raise CaptureError(f"{directory}: {exc}") from exc
    files: dict[FrameId, Path] = {}
    for path in images:
        frame_id = _frame_id(path.stem, context=str(path))
        if frame_id in files:
            raise CaptureError(
                f"{path}: duplicate frame {frame_id} (also {files[frame_id]})"
            )
        files[frame_id] = path
    return files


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


def _rotation(qx: float, qy: float, qz: float, qw: float) -> Matrix3:
    length = math.hypot(qx, qy, qz, qw)
    if abs(length - 1.0) > 1e-3:
        raise ValueError("expected a unit quaternion (qx,qy,qz,qw)")
    # Remove export rounding, not a rotation fit.
    a, b, c, d = qx / length, qy / length, qz / length, qw / length
    return (
        (1 - 2 * (b * b + c * c), 2 * (a * b - c * d), 2 * (a * c + b * d)),
        (2 * (a * b + c * d), 1 - 2 * (a * a + c * c), 2 * (b * c - a * d)),
        (2 * (a * c - b * d), 2 * (b * c + a * d), 1 - 2 * (a * a + b * b)),
    )


def _read_poses(path: Path) -> tuple[ExportFormat, dict[FrameId, PoseRecord]]:
    context = str(path)
    poses: dict[FrameId, PoseRecord] = {}
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream, skipinitialspace=True, strict=True)
            header = [name.strip() for name in next(reader, list[str]())]
            if header == _POSE_HEADER:
                export_format: ExportFormat = "legacy_shared_intrinsics"
                width = len(_POSE_HEADER)
            elif header[: len(_POSE_HEADER) + 4] == _POSE_HEADER + _INTRINSICS_HEADER:
                export_format = "per_frame_intrinsics"
                width = len(header)
            else:
                raise ValueError(
                    "expected legacy timestamp, frame, x, y, z, qx, qy, qz, qw header"
                    " (optionally followed by fx, fy, cx, cy and distortion centre)"
                )
            for row in reader:
                frame = row[1] if len(row) > 1 else "<unknown>"
                context = f"{path}:{reader.line_num}: frame {frame}"
                frame_id = _frame_id(frame, context=context)
                if len(row) != width:
                    raise ValueError(f"expected {width} pose CSV fields")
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
                intrinsics: CameraIntrinsics | None = None
                if export_format == "per_frame_intrinsics":
                    fx, fy, cx, cy = [float(value) for value in row[9:13]]
                    if (
                        not all(math.isfinite(v) for v in (fx, fy, cx, cy))
                        or min(fx, fy) <= 0
                    ):
                        raise ValueError(
                            "expected finite per-frame intrinsics and positive focal lengths"
                        )
                    intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy)
                poses[frame_id] = PoseRecord(
                    frame_id=frame_id,
                    timestamp_s=timestamp,
                    camera_to_world=CameraToWorld(
                        rotation=_rotation(qx, qy, qz, qw), translation_m=(x, y, z)
                    ),
                    image_intrinsics=intrinsics,
                )
    except CaptureError:
        raise
    except (OSError, ValueError, csv.Error) as exc:
        raise CaptureError(f"{context}: {exc}") from exc
    if not poses:
        raise CaptureError(f"{path}: no pose records")
    return export_format, poses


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
