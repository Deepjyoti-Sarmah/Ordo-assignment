"""Convert a MultiScan Android (ARCore) export into the Stray Scanner layout.

Source facts (smartscenes/multiscan, scanner/android, read 2026-12-12):
``<name>.jsonl`` has one JSON object per rendered ARCore frame with
``timestamp`` (``Frame.getTimestamp``, ns), ``transform`` (``Camera.getPose``
as a column-major 4×4 local-to-world matrix, OpenGL camera axes: +X right,
+Y up, −Z forward, relative to image readout) and ``intrinsics`` (column-major
3×3 for the unrotated CPU image). ``<name>.mp4`` is the ARCore recording.
``<name>.depth.zlib``/``.confidence.zlib`` are raw-deflate streams of
little-endian uint16 mm / uint8 0–255 rasters, written only when the device
supports the Depth API. ``<name>.json`` metadata gives stream resolutions as
[height, width]. The upstream reconstruction pairs line i, video frame i and
depth frame i by index; this converter does the same.
"""

import json
import math
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ordo.capture import CALIBRATION_SIZE_FILE, CaptureError

# Flip camera Y and Z: OpenGL (+Y up, −Z forward) to optical (+Y down, +Z forward).
_GL_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])
# ARCore confidence is 0–255; Stray Scanner uses 0/1/2. Thresholds are a choice.
_CONFIDENCE_LOW = 64
_CONFIDENCE_HIGH = 192


@dataclass(frozen=True, slots=True, kw_only=True)
class _CameraLine:
    timestamp_ns: int
    camera_to_world_gl: NDArray[np.float64]
    intrinsics: NDArray[np.float64]


def convert_multiscan(
    source: Path, *, output: Path, intrinsics_size: tuple[int, int] | None = None
) -> dict[str, object]:
    """Write a Stray Scanner-layout capture to new directory ``output``.

    Produces ``rgb.mp4`` (symlink to the source video), ``odometry.csv``
    (legacy columns, optical camera-to-world, seconds), ``camera_matrix.csv``
    and ``calibration_size.json`` in the video's pixel domain, ``depth/`` and
    ``confidence/`` when the export has usable depth, and
    ``conversion_report.json``. ``intrinsics_size`` (width, height) overrides
    the image domain of the recorded intrinsics when metadata is missing.
    Raises CaptureError for malformed inputs; never modifies ``source``.
    """
    if output.exists():
        raise ValueError(f"{output}: already exists; refusing to overwrite")
    stem = _single_stem(source)
    video = source / f"{stem}.mp4"
    lines = _read_camera_lines(source / f"{stem}.jsonl")
    metadata = _read_metadata(source / f"{stem}.json")
    video_size, video_frames, rotation = _video_info(video)
    if rotation not in (0, 0.0):
        raise CaptureError(
            f"{video}: rotation metadata {rotation}°; intrinsics and poses are"
            " in sensor readout orientation and this case is unverified"
        )
    domain = intrinsics_size or _stream_size(metadata, 0) or video_size
    if abs(domain[0] / domain[1] - video_size[0] / video_size[1]) > 1e-3:
        raise CaptureError(
            f"{video}: intrinsics domain {domain} and video {video_size} differ in"
            " aspect ratio; the recorded CPU-image intrinsics cannot be rescaled"
        )
    k_stack = np.stack([line.intrinsics for line in lines])
    k = np.median(k_stack, axis=0)
    k_spread = float(np.max(np.abs(k_stack - k)))
    sx, sy = video_size[0] / domain[0], video_size[1] / domain[1]
    fx, fy, cx, cy = k[0, 0] * sx, k[1, 1] * sy, k[0, 2] * sx, k[1, 2] * sy

    depth_size = _stream_size(metadata, 1)
    depth_unit = _metadata_text(metadata, "depth_unit")
    depth = _read_stream(source / f"{stem}.depth.zlib")
    confidence = _read_stream(source / f"{stem}.confidence.zlib")
    depth_note = "no depth stream"
    depth_frames = 0
    if depth and depth_size is None:
        depth_note = "depth present but metadata lacks its resolution; skipped"
    elif depth and depth_size is not None:
        pixel_bytes = 2
        depth_frames = len(depth) // (depth_size[0] * depth_size[1] * pixel_bytes)
        depth_note = f"{depth_unit or 'mm'} depth, {depth_frames} frames"
        if abs(depth_size[0] / depth_size[1] - video_size[0] / video_size[1]) > 1e-2:
            depth_note = f"depth aspect {depth_size} differs from video; skipped"
            depth_frames = 0
    count = min(len(lines), video_frames)
    if depth_frames:
        count = min(count, depth_frames)

    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw\n"]
    for index, line in enumerate(lines[:count]):
        rotation_gl = line.camera_to_world_gl[:3, :3]
        _check_rotation(rotation_gl, context=f"{stem}.jsonl line {index + 1}")
        rotation_optical = rotation_gl @ _GL_TO_OPTICAL
        qx, qy, qz, qw = rotation_to_quaternion(rotation_optical)
        x, y, z = line.camera_to_world_gl[:3, 3]
        rows.append(
            f"{line.timestamp_ns / 1e9:.9f}, {index:06d}, {x:.9g}, {y:.9g}, {z:.9g},"
            f" {qx:.9g}, {qy:.9g}, {qz:.9g}, {qw:.9g}\n"
        )
    (staging / "odometry.csv").write_text("".join(rows), encoding="utf-8")
    (staging / "camera_matrix.csv").write_text(
        f"{fx:.6f}, 0.0, {cx:.6f}\n0.0, {fy:.6f}, {cy:.6f}\n0.0, 0.0, 1.0\n",
        encoding="utf-8",
    )
    (staging / CALIBRATION_SIZE_FILE).write_text(
        json.dumps({"width": video_size[0], "height": video_size[1]}) + "\n",
        encoding="utf-8",
    )
    (staging / "rgb.mp4").symlink_to(video.resolve())
    if depth_frames and depth_size is not None:
        _write_depth(
            staging,
            depth=depth,
            confidence=confidence,
            size=depth_size,
            unit=depth_unit,
            count=count,
        )
    report: dict[str, object] = {
        "source_format": "multiscan_android_arcore",
        "source_stem": stem,
        "frames_written": count,
        "jsonl_lines": len(lines),
        "video_frames": video_frames,
        "depth_frames": depth_frames,
        "pairing": "jsonl line i == video frame i == depth frame i (upstream rule;"
        " not verified against timestamps)",
        "video_size": list(video_size),
        "intrinsics_domain": list(domain),
        "intrinsics_max_frame_deviation_px": round(k_spread, 4),
        "pose_conversion": "camera_to_world_optical = Camera.getPose() column-major"
        " matrix with camera Y and Z negated (OpenGL to optical)",
        "depth": depth_note,
        "imu": "not exported by the MultiScan ARCore activity; no imu.csv",
        "metadata": "present" if metadata is not None else "missing",
    }
    (staging / "conversion_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output)
    return report


def rotation_to_quaternion(
    rotation: NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Return a unit (qx, qy, qz, qw) for a proper 3×3 rotation matrix."""
    m = rotation
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = (
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
            s / 4,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = (
            s / 4,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[2, 1] - m[1, 2]) / s,
        )
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = (
            (m[0, 1] + m[1, 0]) / s,
            s / 4,
            (m[1, 2] + m[2, 1]) / s,
            (m[0, 2] - m[2, 0]) / s,
        )
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = (
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            s / 4,
            (m[1, 0] - m[0, 1]) / s,
        )
    norm = math.hypot(*q)
    return (
        float(q[0]) / norm,
        float(q[1]) / norm,
        float(q[2]) / norm,
        float(q[3]) / norm,
    )


def _single_stem(source: Path) -> str:
    try:
        candidates = sorted(
            path for path in source.iterdir() if path.suffix == ".jsonl"
        )
    except OSError as exc:
        raise CaptureError(f"{source}: {exc}") from exc
    if len(candidates) != 1:
        raise CaptureError(f"{source}: expected exactly one .jsonl camera stream")
    stem = candidates[0].stem
    if not (source / f"{stem}.mp4").is_file():
        raise CaptureError(f"{source / (stem + '.mp4')}: missing video")
    return stem


def _read_camera_lines(path: Path) -> list[_CameraLine]:
    lines: list[_CameraLine] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CaptureError(f"{path}: {exc}") from exc
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        context = f"{path}:{number}"
        try:
            record: object = json.loads(raw)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
            fields = cast(dict[object, object], record)  # narrowed by isinstance
            timestamp = fields.get("timestamp")
            if not isinstance(timestamp, int):
                raise ValueError("expected integer timestamp (ns)")
            transform = _floats(fields.get("transform"), 16, name="transform")
            intrinsics = _floats(fields.get("intrinsics"), 9, name="intrinsics")
        except ValueError as exc:
            raise CaptureError(f"{context}: {exc}") from exc
        pose = transform.reshape(4, 4, order="F")
        if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
            raise CaptureError(f"{context}: transform bottom row is not [0,0,0,1]")
        lines.append(
            _CameraLine(
                timestamp_ns=timestamp,
                camera_to_world_gl=pose,
                intrinsics=intrinsics.reshape(3, 3, order="F"),
            )
        )
    if not lines:
        raise CaptureError(f"{path}: no camera records")
    return lines


def _floats(value: object, count: int, *, name: str) -> NDArray[np.float64]:
    if not isinstance(value, list):
        raise ValueError(f"expected {count} numbers for {name}")
    items = cast(list[object], value)  # narrowed by isinstance
    numbers = [float(v) for v in items if isinstance(v, int | float)]
    if len(numbers) != count or len(items) != count:
        raise ValueError(f"expected {count} numbers for {name}")
    array = np.array(numbers, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite {name}")
    return array


def _read_metadata(path: Path) -> dict[object, object] | None:
    # The app can fail to write metadata on devices without depth support.
    if not path.exists():
        return None
    try:
        record: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CaptureError(f"{path}: {exc}") from exc
    if not isinstance(record, dict):
        raise CaptureError(f"{path}: expected a JSON object")
    return cast(dict[object, object], record)  # narrowed by isinstance


def _stream_size(
    metadata: dict[object, object] | None, index: int
) -> tuple[int, int] | None:
    """Return (width, height) of ``streams[index]`` (stored as [height, width])."""
    if metadata is None:
        return None
    streams = metadata.get("streams")
    if not isinstance(streams, list) or len(cast(list[object], streams)) <= index:
        return None
    stream: object = cast(list[object], streams)[index]
    if not isinstance(stream, dict):
        return None
    resolution = cast(dict[object, object], stream).get("resolution")
    if not isinstance(resolution, list):
        return None
    values = cast(list[object], resolution)
    if len(values) != 2:
        return None
    height, width = values
    if (
        not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        return None
    return (width, height)


def _metadata_text(metadata: dict[object, object] | None, key: str) -> str:
    value = metadata.get(key) if metadata is not None else None
    return value if isinstance(value, str) else ""


def _video_info(video: Path) -> tuple[tuple[int, int], int, float]:
    stream = cv2.VideoCapture(str(video))
    if not stream.isOpened():
        raise CaptureError(f"{video}: cannot open video")
    try:
        size = (
            int(stream.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(stream.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        frames = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        rotation = float(stream.get(cv2.CAP_PROP_ORIENTATION_META))
    finally:
        stream.release()
    if min(size) <= 0 or frames <= 0:
        raise CaptureError(f"{video}: no decodable video stream")
    return size, frames, rotation


def _read_stream(path: Path) -> bytes:
    if not path.exists():
        return b""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CaptureError(f"{path}: {exc}") from exc
    if not data:
        return b""
    # The app writes raw deflate (Deflater nowrap=true); accept zlib headers too.
    for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS):
        try:
            inflater = zlib.decompressobj(wbits)
            return inflater.decompress(data) + inflater.flush()
        except zlib.error:
            continue
    raise CaptureError(f"{path}: not a deflate stream")


def _write_depth(
    staging: Path,
    *,
    depth: bytes,
    confidence: bytes,
    size: tuple[int, int],
    unit: str,
    count: int,
) -> None:
    width, height = size
    pixels = width * height
    (staging / "depth").mkdir()
    has_confidence = len(confidence) >= count * pixels
    if has_confidence:
        (staging / "confidence").mkdir()
    for index in range(count):
        offset = index * pixels * 2
        chunk = depth[offset : offset + pixels * 2]
        if unit == "m":
            metres = np.frombuffer(chunk, dtype="<f2").astype(np.float64)
            depth_mm = np.rint(np.nan_to_num(metres, nan=0.0) * 1000).clip(0, 65535)
        else:
            depth_mm = np.frombuffer(chunk, dtype="<u2")
        frame_id = f"{index:06d}"
        Image.fromarray(depth_mm.astype(np.uint16).reshape(height, width)).save(
            staging / "depth" / f"{frame_id}.png"
        )
        if has_confidence:
            raw = np.frombuffer(
                confidence[index * pixels : (index + 1) * pixels], dtype=np.uint8
            )
            mapped = np.where(
                raw >= _CONFIDENCE_HIGH, 2, np.where(raw >= _CONFIDENCE_LOW, 1, 0)
            ).astype(np.uint8)
            Image.fromarray(mapped.reshape(height, width)).save(
                staging / "confidence" / f"{frame_id}.png"
            )


def _check_rotation(rotation: NDArray[np.float64], *, context: str) -> None:
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3) or not math.isclose(
        float(np.linalg.det(rotation)), 1.0, abs_tol=1e-3
    ):
        raise CaptureError(f"{context}: transform rotation is not orthonormal")
