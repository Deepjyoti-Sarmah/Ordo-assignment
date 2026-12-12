"""Scale-free geometry for SfM walks: stereo extrinsics, metric scale, floor.

All poses here are 4×4 camera-to-world matrices (world = T @ camera, column
vectors, optical axes +X right, +Y down, +Z forward). Lengths are in SfM
units unless a name ends in `_m`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class StereoExtrinsics:
    """Right-camera pose in the left camera frame, summarised over frames.

    `right_from_left` maps left-camera coordinates to right-camera ones
    (x_right = R @ x_left + t). `baseline_sfm` is the median left→right
    camera-centre distance; the spreads say how consistent independent
    per-frame estimates are. `right_centre_in_left` is the median direction
    of the right centre seen from the left camera; +X means the labelled
    right view really is to the right.
    """

    frames: int
    right_from_left: NDArray[np.float64]
    baseline_sfm: float
    baseline_iqr_sfm: float
    baseline_relative_mad: float
    rotation_spread_deg_median: float
    rotation_spread_deg_p90: float
    direction_spread_deg_median: float
    right_centre_in_left: tuple[float, float, float]
    relative_rotation_deg: float


def stereo_extrinsics(
    pairs: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> StereoExtrinsics:
    """Summarise per-frame (left camera_to_world, right camera_to_world) pairs.

    The rotation is the chordal L2 mean of the per-frame relative rotations
    (projected back onto SO(3)); the translation direction and baseline are
    medians. Raises ValueError for fewer than two pairs.
    """
    if len(pairs) < 2:
        raise ValueError("need at least two stereo frames with both views posed")
    rotations: list[NDArray[np.float64]] = []
    centres: list[NDArray[np.float64]] = []
    for left, right in pairs:
        right_from_left = np.linalg.inv(right) @ left
        rotations.append(right_from_left[:3, :3])
        # Right camera centre expressed in the left camera frame.
        centres.append((np.linalg.inv(left) @ right)[:3, 3])
    mean_rotation = _project_to_so3(np.sum(rotations, axis=0))
    centre_array = np.array(centres)
    lengths = np.linalg.norm(centre_array, axis=1)
    baseline = float(np.median(lengths))
    directions = centre_array / lengths[:, None]
    direction = np.median(directions, axis=0)
    direction /= np.linalg.norm(direction)
    rotation_errors = np.array([_angle_deg(r @ mean_rotation.T) for r in rotations])
    direction_errors = np.degrees(np.arccos(np.clip(directions @ direction, -1, 1)))
    centre = direction * baseline
    transform = np.eye(4)
    transform[:3, :3] = mean_rotation
    transform[:3, 3] = -mean_rotation @ centre
    q1, q3 = np.percentile(lengths, [25, 75])
    return StereoExtrinsics(
        frames=len(pairs),
        right_from_left=transform,
        baseline_sfm=baseline,
        baseline_iqr_sfm=float(q3 - q1),
        baseline_relative_mad=float(np.median(np.abs(lengths - baseline)) / baseline),
        rotation_spread_deg_median=float(np.median(rotation_errors)),
        rotation_spread_deg_p90=float(np.percentile(rotation_errors, 90)),
        direction_spread_deg_median=float(np.median(direction_errors)),
        right_centre_in_left=(
            float(direction[0]),
            float(direction[1]),
            float(direction[2]),
        ),
        relative_rotation_deg=_angle_deg(mean_rotation),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Scale:
    """Metres per SfM unit, or unknown; `source` says what fixed it."""

    status: Literal["metric", "unknown"]
    metres_per_unit: float | None
    source: str


UNKNOWN_SCALE = Scale(
    status="unknown",
    metres_per_unit=None,
    source="no physical baseline or measured length supplied",
)


def scale_from_baseline(*, baseline_sfm: float, baseline_m: float) -> Scale:
    """Fix scale from a physical stereo baseline and its reconstructed length."""
    _positive(baseline_sfm, "reconstructed baseline")
    _positive(baseline_m, "physical baseline")
    return Scale(
        status="metric",
        metres_per_unit=baseline_m / baseline_sfm,
        source=(
            f"stereo baseline {baseline_m} m (supplied) / {baseline_sfm:.6g} SfM "
            "units (median reconstructed left-right centre distance)"
        ),
    )


def scale_from_length(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    *,
    length_m: float,
) -> Scale:
    """Fix scale from one measured length between two reconstructed points.

    Same rule as scripts/measure_scale.py: endpoints must be finite and
    distinct and the measured length finite and positive. The length must be
    a real tape measurement; never pass an estimate.
    """
    if not all(math.isfinite(v) for v in (*start, *end)):
        raise ValueError("endpoint coordinates must be finite")
    model = math.dist(start, end)
    if model <= 0:
        raise ValueError("endpoint positions must be distinct")
    _positive(length_m, "measured length")
    return Scale(
        status="metric",
        metres_per_unit=length_m / model,
        source=f"measured length {length_m} m between two reconstructed points",
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScaleFreeFloor:
    """Floor plane n·x = d (SfM units) with `normal` pointing toward the cameras.

    Thresholds are relative to the median camera-to-floor distance, so the
    fit needs no metric scale. `status` is "supported" only if a plane below
    every camera holding at least 1% of points was found within 30° of declared up.
    """

    status: Literal["supported", "unsupported"]
    normal: tuple[float, float, float]
    offset: float
    inlier_fraction: float
    camera_height_median: float
    camera_height_relative_spread: float
    tilt_from_declared_up_deg: float
    declared_up: tuple[float, float, float]
    reason: str


def declared_up_from_cameras(
    camera_to_world: Sequence[NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Mean world direction of the cameras' −Y (image up) axes, normalised.

    Valid for a camera worn upright; it is an assumption, not a measurement.
    """
    ups = np.array([-pose[:3, 1] for pose in camera_to_world])
    up = ups.mean(axis=0)
    return up / np.linalg.norm(up)


def fit_scale_free_floor(
    points: NDArray[np.float64],
    camera_centres: NDArray[np.float64],
    *,
    declared_up: NDArray[np.float64],
    seed: int = 0,
    iterations: int = 600,
) -> ScaleFreeFloor:
    """RANSAC the lowest large plane under the cameras without metric thresholds.

    Points are first restricted to those below the cameras along
    `declared_up`. The inlier band is 2% of the median camera height above
    the lowest 2% of points (a provisional floor); planes tilting more than
    30° from `declared_up` or with a camera on the wrong side are rejected.
    """
    up = declared_up / np.linalg.norm(declared_up)
    rng = np.random.default_rng(seed)
    heights = points @ up
    provisional = float(np.percentile(heights, 2))
    camera_heights = camera_centres @ up - provisional
    scale = float(np.median(camera_heights))
    if not scale > 0:
        return _no_floor(up, "cameras are not above the lowest points")
    band = 0.02 * scale
    low = points[heights <= provisional + 0.3 * scale]
    if len(low) > 200_000:
        low = low[rng.choice(len(low), 200_000, replace=False)]
    best: tuple[NDArray[np.float64], float, int] | None = None
    if len(low) >= 3:
        for a, b, c in rng.integers(0, len(low), size=(iterations, 3)):
            normal = np.cross(low[b] - low[a], low[c] - low[a])
            length = np.linalg.norm(normal)
            if length < 1e-12:
                continue
            normal = normal / length
            if normal @ up < 0:
                normal = -normal
            if np.degrees(np.arccos(np.clip(normal @ up, -1, 1))) > 30:
                continue
            offset = float(normal @ low[a])
            count = int(np.count_nonzero(np.abs(low @ normal - offset) <= band))
            if best is None or count > best[2]:
                best = (normal, offset, count)
    if best is None:
        return _no_floor(up, "no plane within 30 degrees of declared up")
    normal, offset, _ = best
    inliers = low[np.abs(low @ normal - offset) <= band]
    centre = inliers.mean(axis=0)
    refined = np.linalg.svd(inliers - centre, full_matrices=False)[2][2]
    if refined @ up < 0:
        refined = -refined
    offset = float(refined @ centre)
    cam_heights = camera_centres @ refined - offset
    fraction = float(np.count_nonzero(np.abs(points @ refined - offset) <= band)) / len(
        points
    )
    tilt = float(np.degrees(np.arccos(np.clip(refined @ up, -1, 1))))
    median_height = float(np.median(cam_heights))
    reasons: list[str] = []
    if cam_heights.min() <= 0:
        reasons.append("a camera lies on or below the plane")
    # 1%, not ordo.floor's 3%: shelving dominates a supermarket stereo cloud and
    # the plain floor is low-texture, so SGBM returns few floor pixels (a 60-frame
    # GS trial put 1.4% of points on a plane 3 degrees from declared up).
    if fraction < 0.01:
        reasons.append("fewer than 1% of points on the plane")
    return ScaleFreeFloor(
        status="unsupported" if reasons else "supported",
        normal=(float(refined[0]), float(refined[1]), float(refined[2])),
        offset=offset,
        inlier_fraction=fraction,
        camera_height_median=median_height,
        camera_height_relative_spread=float(
            (np.percentile(cam_heights, 90) - np.percentile(cam_heights, 10))
            / median_height
        )
        if median_height > 0
        else float("nan"),
        tilt_from_declared_up_deg=tilt,
        declared_up=(float(up[0]), float(up[1]), float(up[2])),
        reason="; ".join(reasons) or "accepted",
    )


def _no_floor(up: NDArray[np.float64], reason: str) -> ScaleFreeFloor:
    return ScaleFreeFloor(
        status="unsupported",
        normal=(float(up[0]), float(up[1]), float(up[2])),
        offset=0.0,
        inlier_fraction=0.0,
        camera_height_median=float("nan"),
        camera_height_relative_spread=float("nan"),
        tilt_from_declared_up_deg=float("nan"),
        declared_up=(float(up[0]), float(up[1]), float(up[2])),
        reason=reason,
    )


def _positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value}")


def _project_to_so3(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    u, _, vt = np.linalg.svd(matrix)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] = -u[:, -1]
        rotation = u @ vt
    return rotation


def _angle_deg(rotation: NDArray[np.float64]) -> float:
    cosine = (np.trace(rotation) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
