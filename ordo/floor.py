"""Find a supported floor plane in a fused cloud from geometry and camera path.

Geometry alone cannot tell a floor from a ceiling: both are large planes with
every camera on one side. The candidate tests below are measured; the final
floor-vs-ceiling choice uses the capture's declared gravity axis (ARKit's
gravity-aligned world has +Y up), which callers pass in and must report as an
assumption. The fitted normal, not the declared axis, defines the map basis.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

_INLIER_M = 0.02
_MIN_INLIER_FRACTION = 0.03
_MAX_BEYOND_FRACTION = 0.02
_BEYOND_M = 0.05
_CAMERA_HEIGHT_RANGE_M = (0.3, 2.5)
_MAX_TILT_DEG = 30.0
_CANDIDATES = 12
_ITERATIONS = 400
_MAX_FIT_POINTS = 200_000


@dataclass(frozen=True, slots=True, kw_only=True)
class PlaneCandidate:
    """A RANSAC plane n·x = d, unit normal oriented toward the median camera."""

    normal: tuple[float, float, float]
    offset_m: float
    inliers: int
    inlier_fraction: float
    beyond_fraction: float
    camera_height_min_m: float
    camera_height_median_m: float
    camera_height_max_m: float
    tilt_from_declared_up_deg: float
    rejected_because: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class FloorFit:
    """Selected floor (status "supported") or none ("unsupported")."""

    status: Literal["supported", "unsupported"]
    floor: PlaneCandidate | None
    candidates: tuple[PlaneCandidate, ...]
    declared_up: tuple[float, float, float]
    inlier_threshold_m: float


def fit_floor(
    points_m: NDArray[np.float64],
    camera_centres_m: NDArray[np.float64],
    *,
    declared_up: tuple[float, float, float],
    seed: int = 0,
) -> FloorFit:
    """Extract up to twelve planes sequentially and accept the floor-like one.

    A floor candidate must hold ≥3% of points within 2 cm, have ≤2% of points
    more than 5 cm beyond it, keep every camera 0.3–2.5 m on the near side,
    and tilt ≤30° from `declared_up`. Among accepted planes the one with most
    inliers wins. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    up = np.asarray(declared_up, dtype=np.float64)
    up /= np.linalg.norm(up)
    sample = points_m
    if len(sample) > _MAX_FIT_POINTS:
        sample = sample[rng.choice(len(sample), _MAX_FIT_POINTS, replace=False)]
    remaining = sample
    candidates: list[PlaneCandidate] = []
    median_camera = np.median(camera_centres_m, axis=0)
    for _ in range(_CANDIDATES):
        if len(remaining) < 3:
            break
        plane = _ransac(remaining, rng)
        if plane is None:
            break
        normal, offset = plane
        if normal @ median_camera - offset < 0:
            normal, offset = -normal, -offset
        on_plane = np.abs(remaining @ normal - offset) <= _INLIER_M
        candidates.append(_describe(sample, camera_centres_m, normal, offset, up))
        remaining = remaining[~on_plane]
    accepted = [c for c in candidates if not c.rejected_because]
    floor = max(accepted, key=lambda c: c.inliers) if accepted else None
    return FloorFit(
        status="supported" if floor else "unsupported",
        floor=floor,
        candidates=tuple(candidates),
        declared_up=(float(up[0]), float(up[1]), float(up[2])),
        inlier_threshold_m=_INLIER_M,
    )


def _ransac(
    points: NDArray[np.float64], rng: np.random.Generator
) -> tuple[NDArray[np.float64], float] | None:
    best: tuple[NDArray[np.float64], float] | None = None
    best_count = 0
    triples = rng.integers(0, len(points), size=(_ITERATIONS, 3))
    for a, b, c in triples:
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal = normal / length
        offset = float(normal @ points[a])
        count = int(np.count_nonzero(np.abs(points @ normal - offset) <= _INLIER_M))
        if count > best_count:
            best, best_count = (normal, offset), count
    if best is None:
        return None
    # Refine with least squares on the inliers (smallest-variance direction).
    normal, offset = best
    inliers = points[np.abs(points @ normal - offset) <= _INLIER_M]
    centre = inliers.mean(axis=0)
    refined = np.linalg.svd(inliers - centre, full_matrices=False)[2][2]
    if refined @ normal < 0:
        refined = -refined
    return refined, float(refined @ centre)


def _describe(
    points: NDArray[np.float64],
    cameras: NDArray[np.float64],
    normal: NDArray[np.float64],
    offset: float,
    up: NDArray[np.float64],
) -> PlaneCandidate:
    distance = points @ normal - offset
    inliers = int(np.count_nonzero(np.abs(distance) <= _INLIER_M))
    inlier_fraction = inliers / len(points)
    beyond = float(np.count_nonzero(distance < -_BEYOND_M)) / len(points)
    heights = cameras @ normal - offset
    tilt = float(np.degrees(np.arccos(np.clip(normal @ up, -1.0, 1.0))))
    reasons: list[str] = []
    if inlier_fraction < _MIN_INLIER_FRACTION:
        reasons.append(f"inlier fraction < {_MIN_INLIER_FRACTION}")
    if beyond > _MAX_BEYOND_FRACTION:
        reasons.append(f"> {_MAX_BEYOND_FRACTION:.0%} of points lie beyond the plane")
    low, high = _CAMERA_HEIGHT_RANGE_M
    if heights.min() < low or heights.max() > high:
        reasons.append(f"camera heights outside {low}-{high} m")
    if tilt > _MAX_TILT_DEG:
        reasons.append(f"normal tilts > {_MAX_TILT_DEG}° from declared up")
    return PlaneCandidate(
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        offset_m=offset,
        inliers=inliers,
        inlier_fraction=inlier_fraction,
        beyond_fraction=beyond,
        camera_height_min_m=float(heights.min()),
        camera_height_median_m=float(np.median(heights)),
        camera_height_max_m=float(heights.max()),
        tilt_from_declared_up_deg=tilt,
        rejected_because=tuple(reasons),
    )
