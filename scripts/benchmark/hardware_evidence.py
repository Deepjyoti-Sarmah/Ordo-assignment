"""Measure hardware evidence (timing, blur, rolling shutter, FOV) on the Ordo walks.

Reads the private raw videos only through ffprobe/ffmpeg pipes and the sampled
frames under the SfM work directory; it writes JSON and CSV only, never images.

Units: poses are in SfM units in the floor-aligned output frame (+Z up, floor
z = 0). "Nominal metres" scale every length by ``1.4 m / median camera z`` over
all walks, i.e. it assumes a 1.4 m worn-camera height. That assumption is not a
measurement; every nominal-metre value inherits it.
"""

import argparse
import csv
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from numpy.typing import NDArray
from scipy import stats
from scipy.spatial.transform import Rotation

type Floats = NDArray[np.float64]

ASSUMED_CAMERA_HEIGHT_M = 1.4
WALKS: dict[str, tuple[str, ...]] = {
    "mono": ("mono",),
    "stereo_gs": ("left", "right"),
    "stereo_rs": ("left", "right"),
}
VIDEOS = {
    "mono": "Mono.mp4",
    "stereo_gs": "Stereo GS.mp4",
    "stereo_rs": "Stereo RS.mp4",
}
SPEED_BINS_M_S = (0.0, 0.3, 0.6, 0.9, 1.2, math.inf)
ANGULAR_BINS_DEG_S = (0.0, 15.0, 30.0, 60.0, 90.0, math.inf)
# A frame is "blurred" relative to its own walk when its sharpness is below
# half the walk median; absolute Laplacian variance depends on resolution,
# scene and JPEG quality, so only the relative threshold compares walks.
RELATIVE_BLUR_THRESHOLD = 0.5
# The pinhole-equivalent crop a conventional (non-fisheye) camera would see.
PINHOLE_HFOV_DEG = 90.0
MIN_TRACKED_FEATURES = 100
MIN_SKEW_OBSERVATIONS = 40


# ---------------------------------------------------------------- metrics


@dataclass(frozen=True, slots=True)
class IntervalStats:
    """Frame-interval statistics from presentation timestamps (seconds)."""

    frames: int
    duration_s: float
    nominal_fps: float
    median_interval_ms: float
    interval_std_ms: float
    interval_min_ms: float
    interval_max_ms: float
    jitter_p99_abs_ms: float
    gaps_over_1_5x: int
    implied_dropped_frames: int
    intervals_under_0_5x: int
    is_vfr: bool


def interval_stats(pts_s: Floats) -> IntervalStats:
    """Summarise sorted-or-unsorted per-frame PTS (s) against their median interval.

    A gap longer than 1.5 nominal intervals counts as a drop of
    ``round(gap / nominal) - 1`` frames; an interval under half nominal counts
    as a duplicate/irregular stamp. VFR means any interval deviates by more
    than 10% of nominal. Needs at least two timestamps.
    """
    if pts_s.size < 2:
        raise ValueError("interval statistics need at least two timestamps")
    pts = np.sort(pts_s)
    dt = np.diff(pts)
    nominal = float(np.median(dt))
    if nominal <= 0:
        raise ValueError("median frame interval is not positive")
    gaps = dt > 1.5 * nominal
    dropped = int(np.sum(np.round(dt[gaps] / nominal) - 1))
    deviation = np.abs(dt - nominal)
    return IntervalStats(
        frames=int(pts.size),
        duration_s=float(pts[-1] - pts[0]),
        nominal_fps=1.0 / nominal,
        median_interval_ms=nominal * 1e3,
        interval_std_ms=float(np.std(dt)) * 1e3,
        interval_min_ms=float(dt.min()) * 1e3,
        interval_max_ms=float(dt.max()) * 1e3,
        jitter_p99_abs_ms=float(np.percentile(deviation, 99)) * 1e3,
        gaps_over_1_5x=int(np.sum(gaps)),
        implied_dropped_frames=dropped,
        intervals_under_0_5x=int(np.sum(dt < 0.5 * nominal)),
        is_vfr=bool(np.any(deviation > 0.1 * nominal)),
    )


def laplacian_variance(gray: NDArray[np.uint8]) -> float:
    """Variance of the 3x3 Laplacian of an 8-bit grayscale image (higher = sharper)."""
    if gray.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {gray.shape}")
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)
    return float(np.var(lap))


@dataclass(frozen=True, slots=True)
class Motion:
    """Per-frame camera motion from camera-to-world poses.

    ``speed`` is in pose units per second; ``angular_deg_s`` is the total
    rotation rate; ``body_rate_rad_s`` is (N,3) angular velocity in the camera's
    own optical frame (+X right, +Y down, +Z forward), so column 1 is yaw rate
    and column 0 pitch rate.
    """

    speed: Floats
    angular_deg_s: Floats
    body_rate_rad_s: Floats


def camera_motion(camera_to_world: Floats, timestamps_s: Floats) -> Motion:
    """Central-difference motion for (N,4,4) camera-to-world poses at (N,) times.

    Endpoints use one-sided differences. Timestamps must strictly increase.
    """
    n = camera_to_world.shape[0]
    if n < 2 or timestamps_s.shape != (n,):
        raise ValueError("need at least two poses with one timestamp each")
    if np.any(np.diff(timestamps_s) <= 0):
        raise ValueError("timestamps must strictly increase")
    index = np.arange(n, dtype=np.int64)
    lo = np.maximum(index - 1, 0)
    hi = np.minimum(index + 1, n - 1)
    dt = timestamps_s[hi] - timestamps_s[lo]
    positions = camera_to_world[:, :3, 3]
    speed = np.linalg.norm(positions[hi] - positions[lo], axis=1) / dt
    rot = camera_to_world[:, :3, :3]
    relative = np.einsum("nji,njk->nik", rot[lo], rot[hi])  # R_lo^T R_hi
    rotvec = Rotation.from_matrix(relative).as_rotvec()
    body = rotvec / dt[:, None]
    angular = np.degrees(np.linalg.norm(body, axis=1))
    return Motion(speed=speed, angular_deg_s=angular, body_rate_rad_s=body)


def outside_pinhole_crop(
    points_cam: Floats, *, hfov_deg: float, aspect: float
) -> NDArray[np.bool_]:
    """True for camera-frame points (N,3) a centred pinhole of ``hfov_deg`` cannot see.

    ``aspect`` is height/width of the crop, so its vertical half-FOV is
    ``atan(tan(hfov/2) * aspect)``. Points at or behind the image plane are
    outside.
    """
    half = math.tan(math.radians(hfov_deg) / 2.0)
    z = points_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.abs(points_cam[:, 0] / z)
        y = np.abs(points_cam[:, 1] / z)
    return (z <= 0) | (x > half) | (y > half * aspect)


def fisheye_angle_rad(radius_norm: float, k: Sequence[float]) -> float:
    """Incidence angle (rad) for an OpenCV-fisheye distorted normalised radius.

    Solves ``theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8) = radius`` by
    bisection on the range where that polynomial still increases from 0. Returns
    NaN when the fitted model never reaches ``radius`` before it folds back
    (a distortion model extrapolated past the data that fitted it).
    """

    def distorted(theta: float) -> float:
        t2 = theta * theta
        return theta * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4)

    grid = np.linspace(0.0, math.pi, 2001)
    values = np.array([distorted(float(t)) for t in grid])
    folds = np.nonzero(np.diff(values) <= 0)[0]
    limit = int(folds[0]) if folds.size else grid.size - 1
    if values[limit] < radius_norm:
        return math.nan
    lo, hi = 0.0, float(grid[limit])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if distorted(mid) < radius_norm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def row_skew_slope(rows_px: Floats, values: Floats, *, height_px: int) -> float:
    """Least-squares slope of ``values`` against row position in frame heights.

    Returns the change in ``values`` from the top to the bottom of the frame
    (units of ``values``). For a rolling-shutter sensor with readout time T,
    horizontal residuals against a global-shutter model have slope ≈ f·ω·T.
    """
    if rows_px.size < 2:
        raise ValueError("row skew needs at least two observations")
    u = rows_px / float(height_px)
    design = np.column_stack([np.ones_like(u), u])
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return float(coef[1])


def offset_position_error(speed: Floats, *, offset_s: float) -> Floats:
    """Position error (speed units × s) from a constant timestamp offset."""
    return np.abs(speed) * abs(offset_s)


def percentiles(values: Floats) -> dict[str, float]:
    """Median, p10, p90, mean of finite values (NaN when none)."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {
            "n": 0,
            "median": math.nan,
            "p10": math.nan,
            "p90": math.nan,
            "mean": math.nan,
        }
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
        "mean": float(np.mean(v)),
    }


def binned_median(
    x: Floats, y: Floats, edges: Sequence[float]
) -> list[dict[str, float]]:
    """Median of ``y`` within bins of ``x`` given by half-open ``edges``."""
    out: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (x >= lo) & (x < hi) & np.isfinite(y)
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": int(mask.sum()),
                "median": float(np.median(y[mask])) if mask.any() else math.nan,
            }
        )
    return out


def spearman(x: Floats, y: Floats) -> dict[str, float]:
    """Spearman rank correlation and p-value over pairs where both are finite."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return {"rho": math.nan, "p": math.nan, "n": int(mask.sum())}
    result = stats.spearmanr(x[mask], y[mask])
    return {
        "rho": float(result.statistic),
        "p": float(result.pvalue),
        "n": int(mask.sum()),
    }


def linear_fit(x: Floats, y: Floats) -> dict[str, float]:
    """Ordinary least-squares slope/intercept with Pearson r and p-value."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return {"slope": math.nan, "intercept": math.nan, "r": math.nan, "p": math.nan}
    fit = stats.linregress(x[mask], y[mask])
    return {
        "slope": float(fit.slope),
        "slope_stderr": float(fit.stderr),
        "intercept": float(fit.intercept),
        "r": float(fit.rvalue),
        "p": float(fit.pvalue),
        "n": int(mask.sum()),
    }


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class WalkFrames:
    """One walk's registered frames from its ledger, in time order."""

    frame_ids: NDArray[np.int64]
    timestamps_s: Floats
    camera_to_world: Floats  # (N,4,4) of the reference view, output frame, SfM units
    images: dict[str, list[str]]  # view -> image name relative to work/images


def _as_dict(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    items: dict[object, object] = value  # pyright: ignore[reportUnknownVariableType]
    return {str(k): v for k, v in items.items()}


def _as_list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list")
    return list(value)  # pyright: ignore[reportUnknownArgumentType]


def _as_float(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where}: expected a number")
    return float(value)


def load_walk(ledger_path: Path, views: Sequence[str]) -> WalkFrames:
    """Read frames whose every view is registered; fail on a malformed ledger."""
    ledger = _as_dict(json.loads(ledger_path.read_text()), str(ledger_path))
    ids: list[int] = []
    times: list[float] = []
    poses: list[Floats] = []
    images: dict[str, list[str]] = {v: [] for v in views}
    for i, raw in enumerate(_as_list(ledger["frames"], f"{ledger_path}: frames")):
        frame = _as_dict(raw, f"{ledger_path}: frame {i}")
        frame_views = _as_dict(frame["views"], f"{ledger_path}: frame {i} views")
        entries = [
            _as_dict(frame_views.get(v), f"{ledger_path}: frame {i} {v}") for v in views
        ]
        if any(e.get("pose") is None for e in entries):
            continue
        pose = _as_dict(entries[0]["pose"], f"{ledger_path}: frame {i} pose")
        rows = _as_list(pose["camera_to_world"], f"{ledger_path}: frame {i} matrix")
        matrix = np.array(
            [
                [_as_float(c, str(ledger_path)) for c in _as_list(r, str(ledger_path))]
                for r in rows
            ]
        )
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{ledger_path}: frame {i} pose is not a finite 4x4")
        ids.append(int(_as_float(frame["frame_id"], str(ledger_path))))
        times.append(_as_float(frame["timestamp_s"], str(ledger_path)))
        poses.append(matrix)
        for v, e in zip(views, entries, strict=True):
            images[v].append(str(e["image"]))
    return WalkFrames(
        frame_ids=np.array(ids, dtype=np.int64),
        timestamps_s=np.array(times),
        camera_to_world=np.stack(poses),
        images=images,
    )


def nominal_metres_per_unit(trajectory_csv: Path) -> tuple[float, float]:
    """(metres per SfM unit, median camera z) assuming a 1.4 m camera height."""
    with trajectory_csv.open() as fh:
        z = np.array([float(row["z_sfm"]) for row in csv.DictReader(fh)])
    median_z = float(np.median(z))
    return ASSUMED_CAMERA_HEIGHT_M / median_z, median_z


def probe_pts(video: Path) -> Floats:
    """Per-packet video PTS (s) via ffprobe; packets are frames for H.264 in MP4."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return np.array([float(line.split(",")[0]) for line in out.split() if line.strip()])


def probe_streams(video: Path) -> list[dict[str, str]]:
    """Codec type/name and handler tags of every stream (looking for IMU/metadata)."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,codec_tag_string:stream_tags=handler_name",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    streams = _as_list(_as_dict(json.loads(out), str(video))["streams"], str(video))
    result: list[dict[str, str]] = []
    for s in streams:
        d = _as_dict(s, str(video))
        tags = _as_dict(d.get("tags", {}), str(video))
        result.append(
            {
                "index": str(d.get("index")),
                "codec_type": str(d.get("codec_type")),
                "codec_name": str(d.get("codec_name")),
                "handler": str(tags.get("handler_name", "")),
            }
        )
    return result


def consecutive_frame_differences(video: Path) -> Floats:
    """Mean absolute gray difference between consecutive decoded frames at 80 px width.

    Decodes through an ffmpeg pipe (4 threads); no frame is written to disk.
    """
    width, height = 80, 46
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "4",
            "-i",
            str(video),
            "-vf",
            f"scale={width}:{height},format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    frames = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, height, width)
    return (
        np.abs(np.diff(frames.astype(np.int16), axis=0))
        .mean(axis=(1, 2))
        .astype(np.float64)
    )


# ---------------------------------------------------------------- analyses


def timing_report(video: Path) -> dict[str, object]:
    pts = probe_pts(video)
    diffs = consecutive_frame_differences(video)
    return {
        "streams": probe_streams(video),
        "intervals": asdict(interval_stats(pts)),
        "decoded_frames": int(diffs.size + 1),
        "identical_consecutive_frames": int(np.sum(np.equal(diffs, 0.0))),
        "near_identical_consecutive_frames_lt_0_25_gray": int(np.sum(diffs < 0.25)),
        "consecutive_diff_gray": percentiles(diffs),
    }


@dataclass(frozen=True, slots=True)
class Residuals:
    """Rig-model reprojection residuals of one registered image (pixels)."""

    count: int
    unprojectable: int  # observations the refined camera model cannot project
    mean_px: float
    mean_abs_dy_px: float
    skew_dx_px: float  # top-to-bottom slope of (projected - observed) x
    skew_dy_px: float
    inside_crop: int
    focal_px: float


@dataclass(frozen=True, slots=True)
class ImageObservations:
    """Per-image residual summary plus per-observation geometry for pooling."""

    residuals: Residuals
    outside_crop: NDArray[np.bool_]
    horizontal_angle_deg: Floats  # atan2(x, z) of each observed point, camera frame
    point_ids: list[int]


def image_observations(
    model: pycolmap.Reconstruction, image: pycolmap.Image
) -> ImageObservations:
    """Project every triangulated observation of ``image`` with its refined camera.

    Residuals are projected minus observed pixels. Observations whose
    projection is non-finite are counted in ``unprojectable`` and excluded from
    residual statistics, but still classified against the pinhole crop.
    """
    observed = [p for p in image.points2D if p.has_point3D()]
    camera = model.camera(image.camera_id)
    ids = [p.point3D_id for p in observed]
    if not observed:
        empty = Residuals(
            0, 0, math.nan, math.nan, math.nan, math.nan, 0, camera.mean_focal_length()
        )
        return ImageObservations(empty, np.zeros(0, dtype=np.bool_), np.zeros(0), ids)
    xyz = np.array([model.points3D[i].xyz for i in ids], dtype=np.float64)
    uv = np.array([p.xy for p in observed], dtype=np.float64)
    pose = image.cam_from_world()
    in_cam = (np.asarray(pose.rotation.matrix()) @ xyz.T).T + np.asarray(
        pose.translation
    )
    projected = np.asarray(camera.img_from_cam(in_cam), dtype=np.float64)
    residual = projected - uv
    finite = np.all(np.isfinite(residual), axis=1)
    outside = outside_pinhole_crop(
        in_cam, hfov_deg=PINHOLE_HFOV_DEG, aspect=camera.height / camera.width
    )
    r = residual[finite]
    rows = uv[finite, 1]
    enough = rows.size >= MIN_SKEW_OBSERVATIONS
    nan = math.nan
    return ImageObservations(
        residuals=Residuals(
            count=len(observed),
            unprojectable=int(np.sum(~finite)),
            mean_px=float(np.linalg.norm(r, axis=1).mean()) if r.size else nan,
            mean_abs_dy_px=float(np.abs(r[:, 1]).mean()) if r.size else nan,
            skew_dx_px=row_skew_slope(rows, r[:, 0], height_px=camera.height)
            if enough
            else nan,
            skew_dy_px=row_skew_slope(rows, r[:, 1], height_px=camera.height)
            if enough
            else nan,
            inside_crop=int(np.sum(~outside)),
            focal_px=camera.mean_focal_length(),
        ),
        outside_crop=outside,
        horizontal_angle_deg=np.degrees(np.arctan2(in_cam[:, 0], in_cam[:, 2])),
        point_ids=ids,
    )


def camera_hfov_deg(camera: pycolmap.Camera) -> float:
    """Horizontal FOV across the image centre row from the refined fisheye model."""
    fx, _, cx, _, *k = list(camera.params)
    left = fisheye_angle_rad(cx / fx, k)
    right = fisheye_angle_rad((camera.width - cx) / fx, k)
    return math.degrees(left + right)


def sharpness(images_dir: Path, names: Sequence[str]) -> Floats:
    values: list[float] = []
    for name in names:
        gray = cv2.imread(str(images_dir / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(images_dir / name)
        values.append(laplacian_variance(np.asarray(gray, dtype=np.uint8)))
    return np.array(values)


def analyse_walk(
    walk: str,
    frames: WalkFrames,
    *,
    model: pycolmap.Reconstruction,
    images_dir: Path,
    metres_per_unit: float,
    frame_interval_s: float,
    rows_out: list[dict[str, object]],
) -> dict[str, object]:
    motion = camera_motion(frames.camera_to_world, frames.timestamps_s)
    speed_m_s = motion.speed * metres_per_unit
    by_name = {model.image(i).name: model.image(i) for i in model.reg_image_ids()}
    turning = motion.angular_deg_s >= np.percentile(motion.angular_deg_s, 75)
    views: dict[str, object] = {}
    for view, names in frames.images.items():
        sharp = sharpness(images_dir, names)
        rel = sharp / np.median(sharp)
        res_list: list[Residuals] = []
        obs_outside = 0
        obs_total = 0
        point_inside: dict[int, bool] = {}
        angles: list[Floats] = []
        for name in names:
            obs = image_observations(model, by_name[name])
            res_list.append(obs.residuals)
            obs_outside += int(obs.outside_crop.sum())
            obs_total += obs.outside_crop.size
            angles.append(np.abs(obs.horizontal_angle_deg))
            for pid, out in zip(obs.point_ids, obs.outside_crop, strict=True):
                point_inside[pid] = point_inside.get(pid, False) or not bool(out)
        abs_angle = np.concatenate(angles)
        count = np.array([r.count for r in res_list], dtype=np.float64)
        inside = np.array([r.inside_crop for r in res_list], dtype=np.float64)
        mean_px = np.array([r.mean_px for r in res_list])
        dy_px = np.array([r.mean_abs_dy_px for r in res_list])
        skew_dx = np.array([r.skew_dx_px for r in res_list])
        skew_dy = np.array([r.skew_dy_px for r in res_list])
        focal = float(np.median([r.focal_px for r in res_list]))
        yaw_px_s = motion.body_rate_rad_s[:, 1] * focal
        pitch_px_s = motion.body_rate_rad_s[:, 0] * focal
        frac_outside = 1.0 - inside / np.maximum(count, 1)
        camera = model.camera(by_name[names[0]].camera_id)
        for i, name in enumerate(names):
            rows_out.append(
                {
                    "walk": walk,
                    "view": view,
                    "frame_id": int(frames.frame_ids[i]),
                    "timestamp_s": float(frames.timestamps_s[i]),
                    "speed_nominal_m_s": float(speed_m_s[i]),
                    "angular_deg_s": float(motion.angular_deg_s[i]),
                    "yaw_rate_deg_s": math.degrees(motion.body_rate_rad_s[i, 1]),
                    "pitch_rate_deg_s": math.degrees(motion.body_rate_rad_s[i, 0]),
                    "laplacian_var": float(sharp[i]),
                    "sharpness_rel_median": float(rel[i]),
                    "observations": int(count[i]),
                    "observations_inside_90deg_crop": int(inside[i]),
                    "reproj_mean_px": float(mean_px[i]),
                    "reproj_mean_abs_dy_px": float(dy_px[i]),
                    "skew_dx_px": float(skew_dx[i]),
                    "skew_dy_px": float(skew_dy[i]),
                    "image": name,
                }
            )
        yaw_fit = linear_fit(yaw_px_s, skew_dx)
        pitch_fit = linear_fit(pitch_px_s, skew_dy)
        views[view] = {
            "image_size_px": [camera.width, camera.height],
            "focal_px": focal,
            "hfov_deg_from_model": camera_hfov_deg(camera),
            "observed_abs_horizontal_angle_deg": {
                "p50": float(np.percentile(abs_angle, 50)),
                "p90": float(np.percentile(abs_angle, 90)),
                "p99": float(np.percentile(abs_angle, 99)),
                "max": float(abs_angle.max()),
            },
            "unprojectable_observations": int(sum(r.unprojectable for r in res_list)),
            "blur": {
                "laplacian_var": percentiles(sharp),
                "spearman_sharpness_vs_speed": spearman(speed_m_s, sharp),
                "spearman_sharpness_vs_angular": spearman(motion.angular_deg_s, sharp),
                "relative_sharpness_by_speed_m_s": binned_median(
                    speed_m_s, rel, SPEED_BINS_M_S
                ),
                "relative_sharpness_by_angular_deg_s": binned_median(
                    motion.angular_deg_s, rel, ANGULAR_BINS_DEG_S
                ),
                "fraction_below_half_median": float(
                    np.mean(rel < RELATIVE_BLUR_THRESHOLD)
                ),
                "fraction_below_half_median_turning": float(
                    np.mean(rel[turning] < RELATIVE_BLUR_THRESHOLD)
                ),
                "fraction_below_half_median_not_turning": float(
                    np.mean(rel[~turning] < RELATIVE_BLUR_THRESHOLD)
                ),
                "fraction_laplacian_var_below_100": float(np.mean(sharp < 100)),
                "smear_px_per_ms_exposure_at_angular_p50_p90_p99": [
                    float(
                        np.radians(np.percentile(motion.angular_deg_s, q)) * focal / 1e3
                    )
                    for q in (50, 90, 99)
                ],
            },
            "residuals": {
                "reproj_mean_px": percentiles(mean_px),
                "reproj_by_angular_deg_s": binned_median(
                    motion.angular_deg_s, mean_px, ANGULAR_BINS_DEG_S
                ),
                "abs_dy_by_angular_deg_s": binned_median(
                    motion.angular_deg_s, dy_px, ANGULAR_BINS_DEG_S
                ),
                "spearman_reproj_vs_angular": spearman(motion.angular_deg_s, mean_px),
                "row_skew_dx_vs_yaw_px_s": yaw_fit,
                "row_skew_dy_vs_pitch_px_s": pitch_fit,
                "implied_readout_ms_from_yaw": abs(yaw_fit["slope"]) * 1e3,
                "implied_readout_ms_from_pitch": abs(pitch_fit["slope"]) * 1e3,
            },
            "fisheye_coverage": {
                "crop": f"centred pinhole, {PINHOLE_HFOV_DEG:.0f} deg HFOV, same aspect",
                "observations": obs_total,
                "fraction_observations_outside_crop": obs_outside / max(obs_total, 1),
                "fraction_outside_turning": percentiles(frac_outside[turning]),
                "fraction_outside_not_turning": percentiles(frac_outside[~turning]),
                "points_seen": len(point_inside),
                "fraction_points_never_inside_crop": float(
                    np.mean([not v for v in point_inside.values()])
                ),
                "frames_below_min_features_full": int(
                    np.sum(count < MIN_TRACKED_FEATURES)
                ),
                "frames_below_min_features_crop": int(
                    np.sum(inside < MIN_TRACKED_FEATURES)
                ),
                "min_features": MIN_TRACKED_FEATURES,
                "observations_per_frame_full": percentiles(count),
                "observations_per_frame_crop": percentiles(inside),
            },
        }
    offset_m = offset_position_error(speed_m_s, offset_s=frame_interval_s)
    return {
        "frames": int(frames.frame_ids.size),
        "speed_nominal_m_s": percentiles(speed_m_s),
        "angular_deg_s": percentiles(motion.angular_deg_s),
        "angular_deg_s_p99": float(np.percentile(motion.angular_deg_s, 99)),
        "yaw_rate_abs_deg_s": percentiles(
            np.degrees(np.abs(motion.body_rate_rad_s[:, 1]))
        ),
        "turning_threshold_deg_s_p75": float(np.percentile(motion.angular_deg_s, 75)),
        "one_frame_offset": {
            "offset_s": frame_interval_s,
            "position_error_cm": percentiles(offset_m * 100),
            "rotation_error_deg": percentiles(motion.angular_deg_s * frame_interval_s),
            "lateral_error_cm_at_2m_from_rotation": percentiles(
                np.radians(motion.angular_deg_s * frame_interval_s) * 200
            ),
        },
        "views": views,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="ordo sfm output dir")
    parser.add_argument(
        "--videos", type=Path, required=True, help="dir with raw Ordo videos"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run: Path = args.run
    videos: Path = args.videos
    output: Path = args.output
    cv2.setNumThreads(4)
    output.mkdir(parents=True, exist_ok=True)

    timing = {walk: timing_report(videos / name) for walk, name in VIDEOS.items()}
    metres_per_unit, median_z = nominal_metres_per_unit(
        run / "joint" / "trajectory.csv"
    )
    model = pycolmap.Reconstruction(str(run / "work" / "sparse_rig"))
    rows: list[dict[str, object]] = []
    walks: dict[str, object] = {}
    for walk, views in WALKS.items():
        frames = load_walk(run / walk / "ledger.json", views)
        interval_ms = _as_float(
            _as_dict(timing[walk]["intervals"], walk)["median_interval_ms"], walk
        )
        walks[walk] = analyse_walk(
            walk,
            frames,
            model=model,
            images_dir=run / "work" / "images",
            metres_per_unit=metres_per_unit,
            frame_interval_s=interval_ms / 1e3,
            rows_out=rows,
        )
    report = {
        "scale": {
            "assumed_camera_height_m": ASSUMED_CAMERA_HEIGHT_M,
            "median_camera_z_sfm": median_z,
            "nominal_metres_per_sfm_unit": metres_per_unit,
            "note": "nominal metres assume the camera is worn at 1.4 m; not measured",
        },
        "pose_sampling_hz": 3.0,
        "timing": timing,
        "walks": walks,
    }
    (output / "hardware_evidence.json").write_text(json.dumps(report, indent=1) + "\n")
    with (output / "per_frame.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"wrote {output / 'hardware_evidence.json'} and per_frame.csv ({len(rows)} rows)"
    )


if __name__ == "__main__":
    main()
