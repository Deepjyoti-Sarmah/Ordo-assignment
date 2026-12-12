"""Convert one LaMAR HoloLens 2 Capture-format session into the Stray Scanner layout.

Format facts (see docs/capture/lamar.md for sources):

- Timestamps are integer microseconds on one device clock shared by
  trajectories.txt, images.txt, depths.txt, gravity.txt and imu.txt.
- trajectories.txt rows are `timestamp, rig_id, qw, qx, qy, qz, tx, ty, tz`
  and map rig coordinates to world coordinates (`p_world = R p_rig + t`).
- rigs.txt rows are `rig_id, sensor_id, qw, qx, qy, qz, tx, ty, tz` and map
  sensor coordinates to rig coordinates.
- Cameras use the COLMAP/OpenCV optical frame (+X right, +Y down, +Z forward),
  the same frame as the Stray export, so no axis flip is needed.
- Depth PNGs are 16-bit millimetres of *ray length* (not z). `depth_LUT.npy`
  maps each depth pixel (row, col) to (x, y) on the depth sensor's z=1 plane.

Output camera-to-world = world_from_rig(t) · rig_from_camera, optionally
premultiplied by one fixed gravity rotation. Poses are used only where
trajectories.txt has a row at exactly the image or depth timestamp; nothing
is interpolated.
"""

import bisect
import csv
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ordo.capture import CALIBRATION_SIZE_FILE, CameraIntrinsics

type TimestampUs = int
type SensorId = str

LICENSE = "CC BY-SA 4.0"
SOURCE = "LaMAR (ETH Zurich / Microsoft), https://lamar.ethz.ch/"
# Grey VLC cameras in preference order: the front pair look where the wearer
# looks; hetlf is also the rig origin, so its extrinsic is (near) a pure rotation.
_CAMERA_PREFERENCE = ("hetlf", "hetrf", "hetll", "hetrr")
_DEPTH_SENSOR = "depth"


class LamarError(ValueError):
    """A session file is missing, malformed, or inconsistent."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RigidTransform:
    """Maps points from a source frame to a target frame: p_target = R p_source + t.

    `rotation` is a read-only (3, 3) float64 array and `translation_m` a
    read-only (3,) float64 array in metres.
    """

    rotation: NDArray[np.float64]
    translation_m: NDArray[np.float64]

    @staticmethod
    def from_quaternion(
        qw: float, qx: float, qy: float, qz: float, *, translation_m: Sequence[float]
    ) -> "RigidTransform":
        """Build from a (near) unit quaternion in w-first order; rejects |q| off by >1e-3."""
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise ValueError(f"expected a unit quaternion, got norm {norm}")
        w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        return RigidTransform.of(rotation, np.asarray(translation_m, dtype=np.float64))

    @staticmethod
    def of(
        rotation: NDArray[np.float64], translation_m: NDArray[np.float64]
    ) -> "RigidTransform":
        """Copy and freeze the arrays after checking shape and finiteness."""
        r = np.array(rotation, dtype=np.float64)
        t = np.array(translation_m, dtype=np.float64).reshape(-1)
        if r.shape != (3, 3) or t.shape != (3,):
            raise ValueError("expected a (3, 3) rotation and (3,) translation")
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t))):
            raise ValueError("expected a finite transform")
        r.setflags(write=False)
        t.setflags(write=False)
        return RigidTransform(rotation=r, translation_m=t)

    def then(self, outer: "RigidTransform") -> "RigidTransform":
        """Return `outer · self`: apply self first, then outer."""
        return RigidTransform.of(
            outer.rotation @ self.rotation,
            outer.rotation @ self.translation_m + outer.translation_m,
        )

    def inverse(self) -> "RigidTransform":
        """Return the transform from the target frame back to the source frame."""
        return RigidTransform.of(
            self.rotation.T, -(self.rotation.T @ self.translation_m)
        )

    def apply(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transform an (N, 3) array of points."""
        return points @ self.rotation.T + self.translation_m

    def quaternion_xyzw(self) -> tuple[float, float, float, float]:
        """Unit quaternion (qx, qy, qz, qw) with qw ≥ 0."""
        m = self.rotation
        trace = float(m[0, 0] + m[1, 1] + m[2, 2])
        if trace > 0:
            s = 2.0 * math.sqrt(trace + 1.0)
            w, x = 0.25 * s, float(m[2, 1] - m[1, 2]) / s
            y, z = float(m[0, 2] - m[2, 0]) / s, float(m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + float(m[0, 0] - m[1, 1] - m[2, 2]))
            w, x = float(m[2, 1] - m[1, 2]) / s, 0.25 * s
            y, z = float(m[0, 1] + m[1, 0]) / s, float(m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + float(m[1, 1] - m[0, 0] - m[2, 2]))
            w, x = float(m[0, 2] - m[2, 0]) / s, float(m[0, 1] + m[1, 0]) / s
            y, z = 0.25 * s, float(m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + float(m[2, 2] - m[0, 0] - m[1, 1]))
            w, x = float(m[1, 0] - m[0, 1]) / s, float(m[0, 2] + m[2, 0]) / s
            y, z = float(m[1, 2] + m[2, 1]) / s, 0.25 * s
        sign = -1.0 if w < 0 else 1.0
        norm = math.sqrt(w * w + x * x + y * y + z * z) * sign
        return (x / norm, y / norm, z / norm, w / norm)


@dataclass(frozen=True, slots=True, kw_only=True)
class PinholeCamera:
    """A sensors.txt camera: PINHOLE model, raster size in pixels (width, height)."""

    sensor_id: SensorId
    name: str
    width: int
    height: int
    intrinsics: CameraIntrinsics


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorRecord:
    """One images.txt or depths.txt row; `path` is absolute under raw_data/."""

    timestamp_us: TimestampUs
    path: Path


@dataclass(frozen=True, slots=True, kw_only=True)
class LamarSession:
    """Parsed session metadata; no image or depth pixels decoded.

    Record lists are sorted by timestamp. `world_from_rig` holds the
    trajectories.txt rows for `rig_id` in the kept sub-map component; a
    timestamp absent from it has no pose. Odometry is only consistent within
    one component (RAW-DATA.md), so poses of other components are dropped and
    their timestamps listed in `poses_in_other_components`.
    `component_sizes` counts poses per component ID ({} if no components.txt).
    """

    directory: Path
    session_id: str
    rig_id: str
    cameras: Mapping[SensorId, PinholeCamera]
    rig_from_sensor: Mapping[SensorId, RigidTransform]
    world_from_rig: Mapping[TimestampUs, RigidTransform]
    images: Mapping[SensorId, Sequence[SensorRecord]]
    depths: Sequence[SensorRecord]
    down_in_rig: Mapping[TimestampUs, tuple[float, float, float]]
    kept_component: int | None
    component_sizes: Mapping[int, int]
    poses_in_other_components: frozenset[TimestampUs]


def read_session(directory: Path) -> LamarSession:
    """Parse sensors, rigs, trajectories, images, depths and gravity text files.

    Raises LamarError naming the file and line for malformed rows, more than
    one rig, or a camera that is not PINHOLE. depths.txt, gravity.txt and
    components.txt are optional; with components, the largest one is kept.
    """
    cameras: dict[SensorId, PinholeCamera] = {}
    for line, row in _rows(directory / "sensors.txt", required=True):
        if len(row) >= 3 and row[2] == "camera":
            if len(row) != 10 or row[3] != "PINHOLE":
                raise LamarError(
                    f"{directory / 'sensors.txt'}:{line}: expected"
                    " `id, name, camera, PINHOLE, w, h, fx, fy, cx, cy`"
                )
            w, h = int(row[4]), int(row[5])
            fx, fy, cx, cy = (float(v) for v in row[6:10])
            cameras[row[0]] = PinholeCamera(
                sensor_id=row[0],
                name=row[1],
                width=w,
                height=h,
                intrinsics=CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy),
            )
    rig_ids: set[str] = set()
    rig_from_sensor: dict[SensorId, RigidTransform] = {}
    for line, row in _rows(directory / "rigs.txt", required=True):
        rig_ids.add(row[0])
        rig_from_sensor[row[1]] = _pose(row[2:], context=f"rigs.txt:{line}")
    if len(rig_ids) != 1:
        raise LamarError(f"{directory / 'rigs.txt'}: expected one rig, got {rig_ids}")
    rig_id = next(iter(rig_ids))
    world_from_rig: dict[TimestampUs, RigidTransform] = {}
    for line, row in _rows(directory / "trajectories.txt", required=True):
        if row[1] != rig_id:
            continue
        timestamp = _timestamp(row[0], context=f"trajectories.txt:{line}")
        if timestamp in world_from_rig:
            raise LamarError(f"trajectories.txt:{line}: duplicate pose at {timestamp}")
        world_from_rig[timestamp] = _pose(row[2:], context=f"trajectories.txt:{line}")
    component_of: dict[TimestampUs, int] = {}
    for line, row in _rows(directory / "components.txt", required=False):
        if len(row) != 3 or not row[2].isdecimal():
            raise LamarError(f"components.txt:{line}: expected `timestamp, rig, index`")
        if row[1] == rig_id:
            component_of[_timestamp(row[0], context=f"components.txt:{line}")] = int(
                row[2]
            )
    sizes: dict[int, int] = {}
    for timestamp in world_from_rig:
        if timestamp not in component_of and component_of:
            raise LamarError(f"components.txt: no component for pose at {timestamp}")
        component = component_of.get(timestamp)
        if component is not None:
            sizes[component] = sizes.get(component, 0) + 1
    kept = max(sorted(sizes), key=lambda c: sizes[c]) if sizes else None
    dropped = frozenset(t for t in world_from_rig if component_of.get(t, kept) != kept)
    for timestamp in dropped:
        del world_from_rig[timestamp]
    images: dict[SensorId, list[SensorRecord]] = {}
    for line, row in _rows(directory / "images.txt", required=True):
        images.setdefault(row[1], []).append(
            _record(directory, row, context=f"images.txt:{line}")
        )
    depths = [
        _record(directory, row, context=f"depths.txt:{line}")
        for line, row in _rows(directory / "depths.txt", required=False)
        if row[1] == _DEPTH_SENSOR
    ]
    down_in_rig: dict[TimestampUs, tuple[float, float, float]] = {}
    for line, row in _rows(directory / "gravity.txt", required=False):
        if row[1] == rig_id and len(row) == 5:
            x, y, z = (float(v) for v in row[2:5])
            down_in_rig[_timestamp(row[0], context=f"gravity.txt:{line}")] = (x, y, z)
    return LamarSession(
        directory=directory,
        session_id=directory.name,
        rig_id=rig_id,
        cameras=cameras,
        rig_from_sensor=rig_from_sensor,
        world_from_rig=world_from_rig,
        images={k: sorted(v, key=lambda r: r.timestamp_us) for k, v in images.items()},
        depths=sorted(depths, key=lambda r: r.timestamp_us),
        down_in_rig={t: v for t, v in down_in_rig.items() if t not in dropped},
        kept_component=kept,
        component_sizes=sizes,
        poses_in_other_components=dropped,
    )


def choose_camera(session: LamarSession, requested: SensorId | None) -> PinholeCamera:
    """Return the requested camera, else the first preferred grey camera with images.

    The HoloLens sessions have no RGB (PV) stream, so the choice is among the
    four grey visible-light tracking cameras. Raises LamarError if none fits.
    """
    candidates = [requested] if requested else list(_CAMERA_PREFERENCE)
    candidates += [] if requested else sorted(session.cameras)
    for sensor_id in candidates:
        if (
            sensor_id in session.cameras
            and sensor_id in session.rig_from_sensor
            and session.images.get(sensor_id)
        ):
            return session.cameras[sensor_id]
    raise LamarError(
        f"{session.directory}: no usable camera {requested or ''} (needs sensors.txt,"
        f" rigs.txt and images.txt entries); cameras: {sorted(session.cameras)}"
    )


def sensor_to_world(
    session: LamarSession, sensor_id: SensorId, timestamp_us: TimestampUs
) -> RigidTransform | None:
    """world_from_rig(t) · rig_from_sensor, or None if t has no trajectory row."""
    world_from_rig = session.world_from_rig.get(timestamp_us)
    if world_from_rig is None:
        return None
    return session.rig_from_sensor[sensor_id].then(world_from_rig)


def gravity_up_alignment(
    session: LamarSession,
) -> tuple[RigidTransform, float, int] | None:
    """Rotation taking the session world to one whose +Y is up (ARKit-like).

    World down is `R_world_from_rig(t) · down_in_rig(t)` for every gravity
    timestamp that has a pose. Returns (rotation, p95 spread of the samples
    about their mean in degrees, sample count), or None without samples.
    """
    samples = [
        pose.rotation @ np.array(down, dtype=np.float64)
        for t, down in session.down_in_rig.items()
        if (pose := session.world_from_rig.get(t)) is not None
    ]
    if not samples:
        return None
    downs = np.array(samples)
    downs /= np.linalg.norm(downs, axis=1, keepdims=True)
    mean = downs.mean(axis=0)
    mean /= np.linalg.norm(mean)
    spread = np.degrees(np.arccos(np.clip(downs @ mean, -1.0, 1.0)))
    rotation = _rotation_between(mean, np.array([0.0, -1.0, 0.0]))
    return (
        RigidTransform.of(rotation, np.zeros(3)),
        float(np.percentile(spread, 95)),
        len(samples),
    )


def nearest_within(
    sorted_timestamps: Sequence[TimestampUs], query: TimestampUs, *, max_dt_us: int
) -> int | None:
    """Index of the timestamp nearest `query` if |Δt| ≤ max_dt_us, else None.

    Ties go to the earlier timestamp.
    """
    if not sorted_timestamps:
        return None
    i = bisect.bisect_left(sorted_timestamps, query)
    best = min(
        (j for j in (i - 1, i) if 0 <= j < len(sorted_timestamps)),
        key=lambda j: (abs(sorted_timestamps[j] - query), j),
    )
    return best if abs(sorted_timestamps[best] - query) <= max_dt_us else None


def assign_depth(
    camera_times: Sequence[TimestampUs],
    depth_times: Sequence[TimestampUs],
    *,
    max_dt_us: int,
) -> dict[int, int]:
    """Map camera index → depth index; each depth frame is used at most once.

    Both sequences must be sorted. Each depth frame goes to its nearest camera
    time within `max_dt_us`; when two depth frames pick one camera frame, the
    closer one wins (ties: earlier depth). One depth frame never feeds two
    output frames, so fused view support is not inflated by reuse.
    """
    best: dict[int, tuple[int, int]] = {}
    for depth_index, stamp in enumerate(depth_times):
        camera_index = nearest_within(camera_times, stamp, max_dt_us=max_dt_us)
        if camera_index is None:
            continue
        candidate = (abs(camera_times[camera_index] - stamp), depth_index)
        if camera_index not in best or candidate < best[camera_index]:
            best[camera_index] = candidate
    return {camera: depth for camera, (_, depth) in best.items()}


def reproject_range_to_camera(
    range_mm: NDArray[np.uint16],
    lut_xy: NDArray[np.float64],
    *,
    camera_from_depth: RigidTransform,
    intrinsics: CameraIntrinsics,
    raster_size: tuple[int, int],
) -> NDArray[np.uint16]:
    """Render a ToF ray-length map as camera z-depth in millimetres.

    `range_mm` is (H, W) ray length in mm (0 = no return); `lut_xy` is
    (H, W, 2) normalized (x, y) on the depth sensor's z=1 plane. Each valid
    ray becomes a 3-D point, is moved into the camera, and is splatted to its
    nearest pixel of a `raster_size` (width, height) raster with `intrinsics`;
    the nearest surface wins. Empty pixels and points at z ≤ 0 are 0. No hole
    filling is done.
    """
    if range_mm.ndim != 2 or lut_xy.shape != (*range_mm.shape, 2):
        raise ValueError(
            f"depth raster {range_mm.shape} does not match LUT {lut_xy.shape}"
        )
    valid = (range_mm > 0) & np.all(np.isfinite(lut_xy), axis=2)
    rays = np.concatenate(
        (lut_xy[valid], np.ones((int(valid.sum()), 1), dtype=np.float64)), axis=1
    )
    distance_m = range_mm[valid].astype(np.float64) / 1000.0
    points = rays / np.linalg.norm(rays, axis=1, keepdims=True) * distance_m[:, None]
    in_camera = camera_from_depth.apply(points)
    z = in_camera[:, 2]
    width, height = raster_size
    out = np.zeros((height, width), dtype=np.uint16)
    front = z > 1e-6
    if not np.any(front):
        return out
    in_camera, z = in_camera[front], z[front]
    u = np.rint(intrinsics.fx * in_camera[:, 0] / z + intrinsics.cx).astype(np.int64)
    v = np.rint(intrinsics.fy * in_camera[:, 1] / z + intrinsics.cy).astype(np.int64)
    z_mm = np.rint(z * 1000.0)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (z_mm < 65535)
    u, v, z_mm = u[inside], v[inside], z_mm[inside].astype(np.uint16)
    # Write far-to-near so the nearest point is the last write per pixel.
    order = np.argsort(-z_mm.astype(np.int64), kind="stable")
    out[v[order], u[order]] = z_mm[order]
    return out


@dataclass(frozen=True, slots=True, kw_only=True)
class ConvertOptions:
    """`stride` keeps every Nth camera image; `max_depth_dt_ms` bounds depth association.

    `depth_scale` divides the camera raster for the depth PNGs (same field of
    view, so `ordo map` rescales K). `gravity_align` rotates the world so +Y is up.
    """

    camera: SensorId | None = None
    stride: int = 1
    max_depth_dt_ms: float = 50.0
    depth_scale: int = 2
    gravity_align: bool = True
    # Above this p95 spread the per-pose gravity estimates disagree too much
    # for one world rotation; the world is then left as recorded.
    max_gravity_spread_deg: float = 2.0
    fps: float = 30.0


def convert_session(
    session_dir: Path, output: Path, *, options: ConvertOptions
) -> dict[str, object]:
    """Write rgb.mp4, odometry.csv, camera_matrix.csv, depth/, imu.csv, frames.csv, provenance.json.

    Output frame k is the k-th kept camera image (frame ID = k, six digits)
    and video sample k. A frame whose image timestamp has no trajectory row
    is left out of odometry.csv and gets no depth; frames.csv says why.
    Depth is written only for frames `assign_depth` pairs with a posed depth
    frame within `max_depth_dt_ms` (one output frame per depth frame). Requires ffmpeg on PATH. Returns the
    provenance record. Raises LamarError for invalid input; `output` must not
    already contain odometry.csv.
    """
    started = time.perf_counter()
    if options.stride < 1 or options.depth_scale < 1 or options.max_depth_dt_ms < 0:
        raise LamarError("stride and depth scale must be ≥1, depth Δt ≥0")
    if shutil.which("ffmpeg") is None:
        raise LamarError("ffmpeg is required on PATH to write rgb.mp4")
    session = read_session(session_dir)
    camera = choose_camera(session, options.camera)
    if (output / "odometry.csv").exists():
        raise LamarError(f"{output}: already contains a converted capture")
    kept = list(session.images[camera.sensor_id])[:: options.stride]
    estimate = gravity_up_alignment(session) if options.gravity_align else None
    alignment = (
        estimate
        if estimate is not None and estimate[1] <= options.max_gravity_spread_deg
        else None
    )
    world_fix = alignment[0] if alignment else RigidTransform.of(np.eye(3), np.zeros(3))
    lut = _read_lut(session_dir / "depth_LUT.npy") if session.depths else None
    has_depth_extrinsic = _DEPTH_SENSOR in session.rig_from_sensor
    posed_depths = [
        d for d in session.depths if d.timestamp_us in session.world_from_rig
    ]
    posed_kept = [
        i for i, r in enumerate(kept) if r.timestamp_us in session.world_from_rig
    ]
    depth_size = (
        camera.width // options.depth_scale,
        camera.height // options.depth_scale,
    )
    depth_k = CameraIntrinsics(
        fx=camera.intrinsics.fx * depth_size[0] / camera.width,
        fy=camera.intrinsics.fy * depth_size[1] / camera.height,
        cx=camera.intrinsics.cx * depth_size[0] / camera.width,
        cy=camera.intrinsics.cy * depth_size[1] / camera.height,
    )
    max_dt_us = round(options.max_depth_dt_ms * 1000)
    pairs = assign_depth(
        [kept[i].timestamp_us for i in posed_kept],
        [d.timestamp_us for d in posed_depths],
        max_dt_us=max_dt_us,
    )
    depth_for_frame = {posed_kept[c]: posed_depths[d] for c, d in pairs.items()}

    output.mkdir(parents=True, exist_ok=True)
    (output / "depth").mkdir(exist_ok=True)
    counts = {"frames": len(kept), "posed": 0, "missing_pose": 0, "with_depth": 0}
    depth_skips: dict[str, int] = {}
    frame_rows: list[list[str]] = []
    odometry_rows: list[list[str]] = []
    for index, record in enumerate(kept):
        frame_id = f"{index:06d}"
        camera_pose = sensor_to_world(session, camera.sensor_id, record.timestamp_us)
        depth_note = ""
        depth_ts = ""
        if camera_pose is None:
            counts["missing_pose"] += 1
            pose_note = (
                "missing: pose is in a different sub-map component"
                if record.timestamp_us in session.poses_in_other_components
                else "missing: no trajectories.txt row at the image timestamp"
            )
        else:
            counts["posed"] += 1
            pose_note = "exact"
            world_from_camera = camera_pose.then(world_fix)
            x, y, z = (float(v) for v in world_from_camera.translation_m)
            qx, qy, qz, qw = world_from_camera.quaternion_xyzw()
            odometry_rows.append(
                [f"{record.timestamp_us / 1e6:.6f}", frame_id]
                + [f"{v:.9f}" for v in (x, y, z, qx, qy, qz, qw)]
            )
            depth_note = _write_depth(
                session,
                frame_id=frame_id,
                camera_pose=camera_pose,
                depth_record=depth_for_frame.get(index),
                lut=lut if has_depth_extrinsic else None,
                intrinsics=depth_k,
                raster_size=depth_size,
                directory=output / "depth",
            )
            if depth_note.startswith("written"):
                counts["with_depth"] += 1
                depth_ts = depth_note.split()[-1]
            else:
                depth_skips[depth_note] = depth_skips.get(depth_note, 0) + 1
        frame_rows.append(
            [
                frame_id,
                str(record.timestamp_us),
                str(record.path.relative_to(session_dir)),
                pose_note,
                depth_ts,
                depth_note if not depth_ts else "written",
            ]
        )
    _write_csv(
        output / "odometry.csv",
        ["timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw"],
        odometry_rows,
    )
    _write_csv(
        output / "frames.csv",
        [
            "frame",
            "timestamp_us",
            "source_image",
            "pose",
            "depth_timestamp_us",
            "depth",
        ],
        frame_rows,
    )
    k = camera.intrinsics
    _write_csv(
        output / "camera_matrix.csv",
        None,
        [[f"{k.fx}", "0", f"{k.cx}"], ["0", f"{k.fy}", f"{k.cy}"], ["0", "0", "1"]],
    )
    # K is in the tracking camera's raster; without this every reader would
    # assume Stray Scanner's 1920x1440 domain.
    (output / CALIBRATION_SIZE_FILE).write_text(
        json.dumps({"width": camera.width, "height": camera.height}) + "\n",
        encoding="utf-8",
    )
    imu_rows = _write_imu(session_dir / "imu.txt", output / "imu.csv")
    _encode_video([r.path for r in kept], output / "rgb.mp4", fps=options.fps)
    provenance: dict[str, object] = {
        "source": SOURCE,
        "license": LICENSE,
        "license_note": "Derived data; redistribution must keep CC BY-SA 4.0 and attribution.",
        "session_id": session.session_id,
        "camera": {
            "sensor_id": camera.sensor_id,
            "name": camera.name,
            "kind": "greyscale VLC tracking camera (the session has no RGB/PV stream)",
            "size_px": [camera.width, camera.height],
            "model": "PINHOLE (sensors.txt publishes no distortion; no undistortion applied)",
        },
        "options": {
            "stride": options.stride,
            "max_depth_dt_ms": options.max_depth_dt_ms,
            "depth_scale": options.depth_scale,
            "gravity_align": options.gravity_align,
            "fps": options.fps,
        },
        "conversions": [
            "timestamps: integer microseconds → odometry.csv seconds (same device clock)",
            "pose: camera_to_world = world_fix · world_from_rig(t) · rig_from_camera;"
            " trajectories.txt is rig-to-world and rigs.txt camera-to-rig;"
            " the optical frame (+X right, +Y down, +Z forward) is unchanged",
            "pose: only exact trajectory timestamps are used; no interpolation",
            "video: greyscale JPEGs encoded as H.264 yuv420p, one sample per kept"
            " image in timestamp order (frame k = sample k); pixels are grey, not RGB",
            "depth: ray length (mm) × depth_LUT unit rays → 3-D in the depth sensor,"
            " world_from_rig(t_depth) · rig_from_depth, into the camera at t_image,"
            " z-buffered splat into a camera raster divided by depth_scale; uint16 mm",
            "imu: accel rows paired with the nearest gyro row within 2 ms; sensor-native"
            " axes (not rotated into the camera); magnetometer dropped",
        ],
        "world": {
            "sub_map_components": {
                str(k): v for k, v in session.component_sizes.items()
            },
            "kept_component": session.kept_component,
            "frame": "session-local device odometry (starts near identity); not the"
            " LaMAR common map frame",
            "gravity_estimate_spread_p95_deg": None
            if estimate is None
            else estimate[1],
            "gravity_alignment": f"not applied (spread > {options.max_gravity_spread_deg}°"
            " or disabled or no gravity.txt); world axes as recorded"
            if alignment is None
            else {
                "rotation_world_fix": alignment[0].rotation.tolist(),
                "down_spread_p95_deg": alignment[1],
                "samples": alignment[2],
            },
        },
        "counts": {
            **counts,
            "depth_frames_in_session": len(session.depths),
            "depth_frames_posed": len(posed_depths),
            "depth_skipped": depth_skips,
            "imu_rows": imu_rows,
            "trajectory_rows": len(session.world_from_rig),
        },
        "intrinsics_depth_raster": {
            "fx": depth_k.fx,
            "fy": depth_k.fy,
            "cx": depth_k.cx,
            "cy": depth_k.cy,
            "size_px": list(depth_size),
        },
        "runtime_s": round(time.perf_counter() - started, 2),
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return provenance


def _write_depth(
    session: LamarSession,
    *,
    frame_id: str,
    camera_pose: RigidTransform,
    depth_record: SensorRecord | None,
    lut: NDArray[np.float64] | None,
    intrinsics: CameraIntrinsics,
    raster_size: tuple[int, int],
    directory: Path,
) -> str:
    if lut is None:
        return "no depth: session has no depth stream, LUT or depth extrinsic"
    if depth_record is None:
        return "no depth: no posed depth frame assigned (see assign_depth)"
    record = depth_record
    depth_pose = sensor_to_world(session, _DEPTH_SENSOR, record.timestamp_us)
    if depth_pose is None:
        return "no depth: depth timestamp has no trajectory row"
    camera_from_depth = depth_pose.then(camera_pose.inverse())
    try:
        with Image.open(record.path, formats=("PNG",)) as image:
            if image.mode != "I;16":
                raise LamarError(f"{record.path}: expected a 16-bit PNG")
            range_mm = np.array(image, dtype=np.uint16)
    except OSError as exc:
        raise LamarError(f"{record.path}: {exc}") from exc
    depth_mm = reproject_range_to_camera(
        range_mm,
        lut,
        camera_from_depth=camera_from_depth,
        intrinsics=intrinsics,
        raster_size=raster_size,
    )
    Image.fromarray(depth_mm).save(directory / f"{frame_id}.png")
    return f"written from {record.timestamp_us}"


def _read_lut(path: Path) -> NDArray[np.float64] | None:
    if not path.exists():
        return None
    lut = np.load(path, allow_pickle=False)
    if lut.ndim != 3 or lut.shape[2] != 2:
        raise LamarError(f"{path}: expected an (H, W, 2) LUT, got {lut.shape}")
    return np.asarray(lut, dtype=np.float64)


def _write_imu(source: Path, target: Path) -> int:
    """Pair each accelerometer row with the nearest gyroscope row (≤2 ms)."""
    accel: list[tuple[int, list[str]]] = []
    gyro: list[tuple[int, list[str]]] = []
    for line, row in _rows(source, required=False):
        if len(row) != 5:
            continue
        stamp = _timestamp(row[0], context=f"imu.txt:{line}")
        if row[1] == "accel_sensor":
            accel.append((stamp, row[2:5]))
        elif row[1] == "gyro_sensor":
            gyro.append((stamp, row[2:5]))
    gyro.sort()
    gyro_times = [t for t, _ in gyro]
    rows: list[list[str]] = []
    for stamp, values in sorted(accel):
        j = nearest_within(gyro_times, stamp, max_dt_us=2000)
        if j is not None:
            rows.append([f"{stamp / 1e6:.6f}", *values, *gyro[j][1]])
    _write_csv(
        target,
        ["timestamp", "a_x", "a_y", "a_z", "alpha_x", "alpha_y", "alpha_z"],
        rows,
    )
    return len(rows)


def _encode_video(images: Sequence[Path], target: Path, *, fps: float) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        for i, path in enumerate(images):
            (Path(scratch) / f"{i:06d}{path.suffix.lower()}").symlink_to(path)
        suffix = images[0].suffix.lower() if images else ".jpg"
        command = [
            "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}",
            "-i", str(Path(scratch) / f"%06d{suffix}"),
            "-c:v", "libx264", "-preset", "veryfast", "-bf", "0", "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(target),
        ]  # fmt: skip
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise LamarError(f"{target}: ffmpeg failed: {result.stderr.strip()}")


def _write_csv(path: Path, header: list[str] | None, rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)


def _rows(path: Path, *, required: bool) -> list[tuple[int, list[str]]]:
    """Comma rows with fields stripped; `#` lines and blank lines skipped."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        if required:
            raise LamarError(f"{path}: {exc}") from exc
        return []
    except OSError as exc:
        raise LamarError(f"{path}: {exc}") from exc
    rows: list[tuple[int, list[str]]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = [f.strip() for f in stripped.split(",")]
        if len(fields) < 2:
            raise LamarError(f"{path}:{number}: expected at least two fields")
        rows.append((number, fields))
    return rows


def _pose(values: list[str], *, context: str) -> RigidTransform:
    # Covariance columns (36 values) may follow; they are not used.
    if len(values) not in (7, 43):
        raise LamarError(f"{context}: expected qw, qx, qy, qz, tx, ty, tz")
    try:
        qw, qx, qy, qz, tx, ty, tz = (float(v) for v in values[:7])
        return RigidTransform.from_quaternion(
            qw, qx, qy, qz, translation_m=(tx, ty, tz)
        )
    except ValueError as exc:
        raise LamarError(f"{context}: {exc}") from exc


def _timestamp(value: str, *, context: str) -> TimestampUs:
    if not value.isdecimal():
        raise LamarError(f"{context}: expected integer microseconds, got {value!r}")
    return int(value)


def _record(directory: Path, row: list[str], *, context: str) -> SensorRecord:
    if len(row) != 3:
        raise LamarError(f"{context}: expected `timestamp, sensor_id, path`")
    return SensorRecord(
        timestamp_us=_timestamp(row[0], context=context),
        path=directory / "raw_data" / row[2],
    )


def _rotation_between(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Smallest rotation taking unit vector `source` onto unit vector `target`."""
    axis = np.cross(source, target)
    sin = float(np.linalg.norm(axis))
    cos = float(source @ target)
    if sin < 1e-12:
        if cos > 0:
            return np.eye(3)
        # Antiparallel: rotate π about any axis orthogonal to source.
        helper = np.array([1.0, 0.0, 0.0]) if abs(source[0]) < 0.9 else np.eye(3)[1]
        axis = np.cross(source, helper)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    axis /= sin
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + sin * skew + (1 - cos) * (skew @ skew)
