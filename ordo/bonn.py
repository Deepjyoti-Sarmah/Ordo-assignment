"""Convert a Bonn RGB-D Dynamic sequence into the Stray Scanner layout `ordo map` reads.

Source: https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/ (retrieved
2026-12-12). The page states the sequences use the TUM RGB-D format, whose
documentation (https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
fixes depth PNGs at 5000 counts per metre with 0 meaning no data. The page
gives RGB intrinsics, says depth is registered to RGB, and maps sensor-frame
geometry into the laser ground-truth frame with
``T_ROS^-1 · T_i · T_ROS · T_m``, where ``T_i`` is the groundtruth.txt row
(a motion-capture marker pose) and ``T_m`` is the calibrated sensor-to-marker
matrix. ``T_m`` as published is a rotation times an isotropic scale of about
1.059; see `factor_sensor_to_marker`.

Output world frame = the Bonn ground-truth (laser model) frame, metres.
"""

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ordo.capture import CALIBRATION_SIZE_FILE

type Matrix4 = NDArray[np.float64]
type ScalePolicy = Literal["publisher", "rigid"]

SOURCE_URL = "https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/"
DEPTH_FORMAT_URL = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats"
DEPTH_COUNTS_PER_M = 5000.0
INTRINSICS = {"fx": 542.822841, "fy": 542.576870, "cx": 315.593520, "cy": 237.756098}
DISTORTION = (0.039903, -0.099343, -0.000730, -0.000144, 0.0)
T_M: Matrix4 = np.array(
    [
        [1.0157, 0.1828, -0.2389, 0.0113],
        [0.0009, -0.8431, -0.6413, -0.0098],
        [-0.3009, 0.6147, -0.8085, 0.0111],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
T_ROS: Matrix4 = np.array(
    [[-1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]]
)
RASTER = (640, 480)  # (width, height) of Bonn RGB and depth PNGs


class BonnError(ValueError):
    """The Bonn sequence is malformed or cannot be converted."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Stamped:
    """One list row: capture-clock seconds and a path relative to the sequence root."""

    timestamp_s: float
    path: str


@dataclass(frozen=True, slots=True, kw_only=True)
class MarkerPose:
    """A groundtruth.txt row as a 4×4 marker-to-mocap transform (metres)."""

    timestamp_s: float
    matrix: Matrix4


@dataclass(frozen=True, slots=True, kw_only=True)
class FramePair:
    """A depth frame and its nearest RGB frame; `gap_s` = |t_rgb − t_depth|."""

    depth: Stamped
    rgb: Stamped
    gap_s: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorToMarker:
    """`T_m` factored as scale · rotation, plus translation (metres).

    `anisotropy` = max/min singular value − 1; near 0 means the scale is isotropic
    and folding it into depth is exact.
    """

    rotation: NDArray[np.float64]
    translation_m: NDArray[np.float64]
    scale: float
    anisotropy: float


def read_list(path: Path) -> list[Stamped]:
    """Parse rgb.txt/depth.txt (`timestamp relative/path`), sorted by time."""
    rows: list[Stamped] = []
    for number, fields in _rows(path):
        if len(fields) != 2:
            raise BonnError(f"{path}:{number}: expected timestamp and path")
        if fields[1].startswith("/") or ".." in fields[1].split("/"):
            raise BonnError(f"{path}:{number}: unsafe relative path {fields[1]!r}")
        rows.append(
            Stamped(timestamp_s=_finite(fields[0], path, number), path=fields[1])
        )
    rows.sort(key=lambda row: row.timestamp_s)
    for earlier, later in zip(rows, rows[1:], strict=False):
        if earlier.timestamp_s == later.timestamp_s:
            raise BonnError(f"{path}: duplicate timestamp {later.timestamp_s}")
    return rows


def read_groundtruth(path: Path) -> list[MarkerPose]:
    """Parse `timestamp tx ty tz qx qy qz qw` rows into time-sorted marker poses."""
    poses: list[MarkerPose] = []
    for number, fields in _rows(path):
        if len(fields) != 8:
            raise BonnError(f"{path}:{number}: expected timestamp tx ty tz qx qy qz qw")
        t, tx, ty, tz, qx, qy, qz, qw = (_finite(v, path, number) for v in fields)
        if abs(math.hypot(qx, qy, qz, qw) - 1.0) > 1e-3:
            raise BonnError(f"{path}:{number}: quaternion is not unit length")
        matrix = np.eye(4)
        matrix[:3, :3] = quaternion_to_matrix((qx, qy, qz, qw))
        matrix[:3, 3] = (tx, ty, tz)
        poses.append(MarkerPose(timestamp_s=t, matrix=matrix))
    poses.sort(key=lambda pose: pose.timestamp_s)
    if not poses:
        raise BonnError(f"{path}: no ground-truth poses")
    return poses


def associate_depth_to_rgb(
    depth: Sequence[Stamped], rgb: Sequence[Stamped], *, max_gap_s: float
) -> tuple[list[FramePair], list[Stamped], list[Stamped]]:
    """Pair each depth frame (time order) with the nearest unused RGB within `max_gap_s`.

    Equal-distance ties go to the earlier RGB. Returns (pairs, unmatched depth,
    unmatched RGB); nothing is dropped silently.
    """
    times = np.array([row.timestamp_s for row in rgb], dtype=np.float64)
    used: set[int] = set()
    pairs: list[FramePair] = []
    unmatched_depth: list[Stamped] = []
    for frame in depth:
        order = np.argsort(np.abs(times - frame.timestamp_s), kind="stable")
        chosen: int | None = None
        for candidate in order:
            if abs(times[candidate] - frame.timestamp_s) > max_gap_s:
                break
            if int(candidate) not in used:
                chosen = int(candidate)
                break
        if chosen is None:
            unmatched_depth.append(frame)
            continue
        used.add(chosen)
        gap = abs(float(times[chosen]) - frame.timestamp_s)
        pairs.append(FramePair(depth=frame, rgb=rgb[chosen], gap_s=gap))
    unmatched_rgb = [row for i, row in enumerate(rgb) if i not in used]
    return pairs, unmatched_depth, unmatched_rgb


def interpolate_marker_pose(
    poses: Sequence[MarkerPose], timestamp_s: float, *, max_bracket_s: float
) -> Matrix4 | None:
    """Marker pose at `timestamp_s`, or None when it cannot be observed.

    Uses the two groundtruth samples bracketing the time (linear translation,
    quaternion slerp). Returns None, never an extrapolation, when the time is
    outside the samples or the bracketing samples are more than `max_bracket_s` apart.
    """
    times = [pose.timestamp_s for pose in poses]
    right = int(np.searchsorted(times, timestamp_s, side="left"))
    if right < len(poses) and times[right] == timestamp_s:
        return poses[right].matrix.copy()
    if right == 0 or right == len(poses):
        return None
    before, after = poses[right - 1], poses[right]
    span = after.timestamp_s - before.timestamp_s
    if span > max_bracket_s:
        return None
    weight = (timestamp_s - before.timestamp_s) / span
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_to_matrix(
        _slerp(
            matrix_to_quaternion(before.matrix[:3, :3]),
            matrix_to_quaternion(after.matrix[:3, :3]),
            weight,
        )
    )
    matrix[:3, 3] = (1 - weight) * before.matrix[:3, 3] + weight * after.matrix[:3, 3]
    return matrix


def factor_sensor_to_marker(t_m: Matrix4 = T_M) -> SensorToMarker:
    """Split `T_m`'s 3×3 block into its nearest rotation (polar factor) and mean scale."""
    u, singular, vt = np.linalg.svd(t_m[:3, :3])
    rotation = u @ vt
    if np.linalg.det(rotation) <= 0:
        raise BonnError("T_m does not contain a proper rotation")
    return SensorToMarker(
        rotation=rotation,
        translation_m=t_m[:3, 3].copy(),
        scale=float(singular.mean()),
        anisotropy=float(singular.max() / singular.min() - 1.0),
    )


def camera_to_world(marker: Matrix4, sensor: SensorToMarker) -> Matrix4:
    """Rigid optical-camera-to-laser-frame pose: ``T_ROS^-1 · marker · T_ROS · [R_m | t_m]``.

    The scale part of `T_m` is not included; callers fold it into depth.
    """
    rigid = np.eye(4)
    rigid[:3, :3] = sensor.rotation
    rigid[:3, 3] = sensor.translation_m
    return np.linalg.inv(T_ROS) @ marker @ T_ROS @ rigid


def depth_counts_to_mm(
    counts: NDArray[np.uint16], *, scale: float
) -> NDArray[np.uint16]:
    """TUM 5000-counts-per-metre depth → millimetres × `scale`; 0 stays 0."""
    millimetres = np.rint(
        counts.astype(np.float64) * (1000.0 * scale / DEPTH_COUNTS_PER_M)
    )
    if millimetres.max(initial=0) > np.iinfo(np.uint16).max:
        raise BonnError("scaled depth exceeds 16-bit millimetres")
    return millimetres.astype(np.uint16)


def convert_bonn(
    sequence: Path,
    *,
    output: Path,
    max_rgb_gap_s: float = 0.02,
    max_pose_bracket_s: float = 0.1,
    scale_policy: ScalePolicy = "publisher",
) -> dict[str, object]:
    """Write depth/, rgb.mp4, odometry.csv, camera_matrix.csv, calibration_size.json
    and provenance.json to `output`.

    Frames are the RGB-associated depth frames in time order, numbered 000000…;
    list rows whose file is absent are reported in provenance, not paired.
    Every frame gets a depth PNG and a video sample; only frames with an
    observed (interpolated) ground-truth pose get an odometry row, so `ordo map`
    ledgers the rest as missing poses. `scale_policy` "publisher" folds `T_m`'s
    scale into depth (exactly the publisher's chain); "rigid" drops it.
    Requires ffmpeg. Returns the provenance record.
    """
    rgb = read_list(sequence / "rgb.txt")
    depth = read_list(sequence / "depth.txt")
    poses = read_groundtruth(sequence / "groundtruth.txt")
    # A listed file absent from the archive is reported, never paired.
    absent = [row.path for row in (*rgb, *depth) if not (sequence / row.path).is_file()]
    rgb = [row for row in rgb if row.path not in absent]
    depth = [row for row in depth if row.path not in absent]
    pairs, unmatched_depth, unmatched_rgb = associate_depth_to_rgb(
        depth, rgb, max_gap_s=max_rgb_gap_s
    )
    if not pairs:
        raise BonnError(f"{sequence}: no depth frame has RGB within {max_rgb_gap_s} s")
    sensor = factor_sensor_to_marker()
    depth_scale = sensor.scale if scale_policy == "publisher" else 1.0
    output.mkdir(parents=True, exist_ok=True)
    (output / "depth").mkdir(exist_ok=True)
    missing: list[str] = []
    rows: list[str] = ["timestamp, frame, x, y, z, qx, qy, qz, qw"]
    encoder = _start_encoder(output / "rgb.mp4")
    assert encoder.stdin is not None
    try:
        for index, pair in enumerate(pairs):
            frame_id = f"{index:06d}"
            counts = _read_png(sequence / pair.depth.path, mode="I;16")
            Image.fromarray(
                depth_counts_to_mm(counts.astype(np.uint16), scale=depth_scale)
            ).save(output / "depth" / f"{frame_id}.png")
            colour = _read_png(sequence / pair.rgb.path, mode="RGB")
            encoder.stdin.write(colour.astype(np.uint8).tobytes())
            marker = interpolate_marker_pose(
                poses, pair.depth.timestamp_s, max_bracket_s=max_pose_bracket_s
            )
            if marker is None:
                missing.append(frame_id)
                continue
            pose = camera_to_world(marker, sensor)
            qx, qy, qz, qw = matrix_to_quaternion(pose[:3, :3])
            x, y, z = pose[:3, 3]
            rows.append(
                f"{pair.depth.timestamp_s:.6f}, {frame_id}, {x:.6f}, {y:.6f}, {z:.6f}, "
                f"{qx:.9f}, {qy:.9f}, {qz:.9f}, {qw:.9f}"
            )
    finally:
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors="replace") if encoder.stderr else ""
        status = encoder.wait()
        if encoder.stderr:
            encoder.stderr.close()
    if status != 0:
        raise BonnError(f"{output / 'rgb.mp4'}: ffmpeg failed: {error.strip()}")
    (output / "odometry.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    k = INTRINSICS
    (output / "camera_matrix.csv").write_text(
        f"{k['fx']},0,{k['cx']}\n0,{k['fy']},{k['cy']}\n0,0,1\n", encoding="utf-8"
    )
    # K is in the 640×480 RGB domain; say so rather than rely on the video size.
    (output / CALIBRATION_SIZE_FILE).write_text(
        json.dumps({"width": RASTER[0], "height": RASTER[1]}) + "\n", encoding="utf-8"
    )
    gaps = [pair.gap_s for pair in pairs]
    provenance: dict[str, object] = {
        "format": "ordo-bonn-conversion-v1",
        "source": {
            "dataset": "Bonn RGB-D Dynamic Dataset",
            "url": SOURCE_URL,
            "sequence": sequence.name,
            "list_sha256": {
                name: _sha256(sequence / name)
                for name in ("rgb.txt", "depth.txt", "groundtruth.txt")
            },
        },
        "world_frame": "Bonn ground-truth laser model frame (publisher T_g chain), metres",
        "depth": {
            "source_counts_per_m": DEPTH_COUNTS_PER_M,
            "source_scale_reference": DEPTH_FORMAT_URL,
            "written_unit": "mm",
            "folded_t_m_scale": depth_scale,
        },
        "intrinsics": {**k, "image_size_px": list(RASTER), "source": SOURCE_URL},
        "distortion": {"coefficients": list(DISTORTION), "applied": False},
        "pose_chain": {
            "formula": "T_ROS^-1 · T_marker(t) · T_ROS · T_m",
            "t_m": T_M.tolist(),
            "t_ros": T_ROS.tolist(),
            "t_m_scale": sensor.scale,
            "t_m_anisotropy": sensor.anisotropy,
            "scale_policy": scale_policy,
            "interpolation": "translation linear, rotation slerp between bracketing samples",
            "max_bracket_s": max_pose_bracket_s,
        },
        "association": {
            "rule": "each depth (time order) takes the nearest unused RGB within max_gap_s",
            "max_gap_s": max_rgb_gap_s,
            "pairs": len(pairs),
            "gap_s_max": max(gaps),
            "gap_s_median": float(np.median(gaps)),
            "unmatched_depth": [row.path for row in unmatched_depth],
            "unmatched_rgb": [row.path for row in unmatched_rgb],
            "listed_but_absent": absent,
        },
        "frames": {
            "written": len(pairs),
            "posed": len(pairs) - len(missing),
            "missing_pose": missing,
        },
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return provenance


def quaternion_to_matrix(q: tuple[float, float, float, float]) -> NDArray[np.float64]:
    """Unit quaternion (x, y, z, w) → 3×3 rotation."""
    x, y, z, w = np.array(q, dtype=np.float64) / math.hypot(*q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quaternion(r: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """3×3 rotation → unit quaternion (x, y, z, w) with w ≥ 0."""
    trace = float(np.trace(r))
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (
            (r[2, 1] - r[1, 2]) / s,
            (r[0, 2] - r[2, 0]) / s,
            (r[1, 0] - r[0, 1]) / s,
            s / 4,
        )
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        v = [0.0, 0.0, 0.0]
        v[i] = s / 4
        v[j] = (r[j, i] + r[i, j]) / s
        v[k] = (r[k, i] + r[i, k]) / s
        q = (v[0], v[1], v[2], (r[k, j] - r[j, k]) / s)
    sign = -1.0 if q[3] < 0 else 1.0
    norm = math.hypot(*q)
    return (
        sign * float(q[0]) / norm,
        sign * float(q[1]) / norm,
        sign * float(q[2]) / norm,
        sign * float(q[3]) / norm,
    )


def _slerp(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float], t: float
) -> tuple[float, float, float, float]:
    qa, qb = np.array(a), np.array(b)
    dot = float(qa @ qb)
    if dot < 0:
        qb, dot = -qb, -dot
    if dot > 0.9995:
        q = qa + t * (qb - qa)
    else:
        theta = math.acos(dot)
        q = (math.sin((1 - t) * theta) * qa + math.sin(t * theta) * qb) / math.sin(
            theta
        )
    q = q / np.linalg.norm(q)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _rows(path: Path) -> list[tuple[int, list[str]]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise BonnError(f"{path}: {exc}") from exc
    return [
        (number, line.split())
        for number, line in enumerate(lines, 1)
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _finite(token: str, path: Path, line: int) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise BonnError(f"{path}:{line}: not a number: {token!r}") from exc
    if not math.isfinite(value):
        raise BonnError(f"{path}:{line}: not finite: {token!r}")
    return value


def _read_png(path: Path, *, mode: str) -> NDArray[np.generic]:
    try:
        with Image.open(path, formats=("PNG",)) as image:
            if image.size != RASTER:
                raise ValueError(f"expected {RASTER} raster, got {image.size}")
            if mode == "RGB":
                return np.asarray(image.convert("RGB"))
            if image.mode not in ("I;16", "I;16B", "I"):
                raise ValueError(f"expected 16-bit depth, got mode {image.mode}")
            return np.asarray(image)
    except (OSError, ValueError, SyntaxError) as exc:
        raise BonnError(f"{path}: {exc}") from exc


def _start_encoder(path: Path) -> subprocess.Popen[bytes]:
    width, height = RASTER
    # One sample per frame, no B-frames, so presentation order is frame order.
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-bf", "0", "-crf", "18", "-pix_fmt", "yuv420p", str(path),
    ]  # fmt: skip
    try:
        return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        raise BonnError(f"{path}: cannot start ffmpeg: {exc}") from exc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
