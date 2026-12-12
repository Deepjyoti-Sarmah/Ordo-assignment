"""Check estimated depth against geometry implied by the metric AR poses.

All poses are optical camera-to-world transforms (+X right, +Y down, +Z
forward) in metres, as produced by ``ordo.capture``. Pixel coordinates are
(u right, v down) in the raster that the given intrinsics describe.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ordo.capture import CameraIntrinsics, CameraToWorld


@dataclass(frozen=True, slots=True, kw_only=True)
class TriangulatedDepths:
    """Accepted correspondences: input row index and axial depth in each view."""

    index: NDArray[np.intp]
    depth_a_m: NDArray[np.float64]
    depth_b_m: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class ScaleFit:
    """One multiplicative correction: ``corrected = scale * estimated``.

    Residuals compare corrected estimates with the triangulated depths used
    for the fit, so they describe agreement, not independent accuracy.
    """

    scale: float
    samples: int
    log_ratio_mad: float
    median_abs_residual_m: float
    p90_abs_residual_m: float
    median_relative_residual: float


@dataclass(frozen=True, slots=True, kw_only=True)
class DepthErrorSummary:
    """Absolute depth disagreement over ``pixels`` compared values."""

    pixels: int
    median_abs_m: float
    p90_abs_m: float
    median_relative: float


def triangulate_depths(
    pixels_a: NDArray[np.float64],
    pixels_b: NDArray[np.float64],
    *,
    intrinsics: CameraIntrinsics,
    pose_a: CameraToWorld,
    pose_b: CameraToWorld,
    max_reprojection_px: float = 1.5,
    min_parallax_deg: float = 1.0,
) -> TriangulatedDepths:
    """Triangulate (N, 2) pixel matches with known poses (linear DLT).

    Rejects points behind either camera, with reprojection error above
    ``max_reprojection_px`` in either view, or with ray parallax below
    ``min_parallax_deg`` (depth is then dominated by pixel noise).
    """
    if pixels_a.shape != pixels_b.shape or pixels_a.ndim != 2 or pixels_a.shape[1] != 2:
        raise ValueError("expected matching (N, 2) pixel arrays")
    k = _k_matrix(intrinsics)
    projections = [k @ _world_to_camera(pose) for pose in (pose_a, pose_b)]
    rows: list[NDArray[np.float64]] = []
    for projection, pixels in zip(projections, (pixels_a, pixels_b), strict=True):
        rows.append(pixels[:, :1] * projection[2] - projection[0])
        rows.append(pixels[:, 1:] * projection[2] - projection[1])
    system = np.stack(rows, axis=1)  # (N, 4, 4)
    if len(system) == 0:
        empty = np.zeros(0)
        return TriangulatedDepths(
            index=np.zeros(0, dtype=np.intp), depth_a_m=empty, depth_b_m=empty
        )
    _, _, vh = np.linalg.svd(system)
    homogeneous = vh[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        world = homogeneous[:, :3] / homogeneous[:, 3:]
    keep = np.isfinite(world).all(axis=1)
    depths: list[NDArray[np.float64]] = []
    for projection, pixels in zip(projections, (pixels_a, pixels_b), strict=True):
        image = np.column_stack((world, np.ones(len(world)))) @ projection.T
        depth = image[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            error = np.hypot(*(image[:, :2] / depth[:, None] - pixels).T)
        keep &= (depth > 0) & (error <= max_reprojection_px)
        depths.append(depth)
    centre_a = np.asarray(pose_a.translation_m)
    centre_b = np.asarray(pose_b.translation_m)
    ray_a, ray_b = world - centre_a, world - centre_b
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.sum(ray_a * ray_b, axis=1) / (
            np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1)
        )
    keep &= np.degrees(np.arccos(np.clip(cosine, -1, 1))) >= min_parallax_deg
    index = np.flatnonzero(keep)
    return TriangulatedDepths(
        index=index, depth_a_m=depths[0][index], depth_b_m=depths[1][index]
    )


def fit_depth_scale(
    triangulated_m: NDArray[np.float64],
    estimated_m: NDArray[np.float64],
    *,
    min_samples: int = 20,
) -> ScaleFit | None:
    """Fit one scale as the median log ratio; None if too few valid samples.

    The median in log space is invariant to which side is called the
    reference and tolerates a large fraction of bad matches.
    """
    valid = (
        np.isfinite(triangulated_m)
        & np.isfinite(estimated_m)
        & (triangulated_m > 0)
        & (estimated_m > 0)
    )
    if int(valid.sum()) < min_samples:
        return None
    reference, estimate = triangulated_m[valid], estimated_m[valid]
    log_ratio = np.log(reference / estimate)
    log_scale = float(np.median(log_ratio))
    scale = math.exp(log_scale)
    residual = np.abs(scale * estimate - reference)
    return ScaleFit(
        scale=scale,
        samples=int(valid.sum()),
        log_ratio_mad=float(np.median(np.abs(log_ratio - log_scale))),
        median_abs_residual_m=float(np.median(residual)),
        p90_abs_residual_m=float(np.percentile(residual, 90)),
        median_relative_residual=float(np.median(residual / reference)),
    )


def sample_depth_bilinear(
    depth_m: NDArray[np.floating], pixels: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Bilinearly sample a raster at (N, 2) pixel centres; NaN outside it."""
    height, width = depth_m.shape
    u, v = pixels[:, 0], pixels[:, 1]
    inside = (u >= 0) & (v >= 0) & (u <= width - 1) & (v <= height - 1)
    u0 = np.clip(np.floor(u).astype(np.intp), 0, max(width - 2, 0))
    v0 = np.clip(np.floor(v).astype(np.intp), 0, max(height - 2, 0))
    du, dv = u - u0, v - v0
    u1, v1 = np.minimum(u0 + 1, width - 1), np.minimum(v0 + 1, height - 1)
    raster = depth_m.astype(np.float64)
    value = (
        raster[v0, u0] * (1 - du) * (1 - dv)
        + raster[v0, u1] * du * (1 - dv)
        + raster[v1, u0] * (1 - du) * dv
        + raster[v1, u1] * du * dv
    )
    return np.where(inside, value, np.nan)


def neighbour_consistency(
    depth_a_m: NDArray[np.floating],
    depth_b_m: NDArray[np.floating],
    *,
    intrinsics: CameraIntrinsics,
    pose_a: CameraToWorld,
    pose_b: CameraToWorld,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (|predicted − observed|, observed) axial depth (m) in view B.

    One entry per positive-depth pixel of A that lands on positive depth in B.

    Back-projects every positive depth in A to world, projects it into B, and
    compares with B's depth at the nearest pixel. Occlusion and disocclusion
    are not masked, so large values include genuine visibility changes.
    """
    rows, cols = np.nonzero(depth_a_m > 0)
    depth = depth_a_m[rows, cols].astype(np.float64)
    k = intrinsics
    camera_a = np.column_stack(
        ((cols - k.cx) * depth / k.fx, (rows - k.cy) * depth / k.fy, depth)
    )
    rotation_a = np.asarray(pose_a.rotation)
    world = camera_a @ rotation_a.T + np.asarray(pose_a.translation_m)
    world_to_b = _world_to_camera(pose_b)
    camera_b = world @ world_to_b[:, :3].T + world_to_b[:, 3]
    z = camera_b[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.rint(k.fx * camera_b[:, 0] / z + k.cx)
        v = np.rint(k.fy * camera_b[:, 1] / z + k.cy)
    height, width = depth_b_m.shape
    inside = (z > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
    observed = depth_b_m[v[inside].astype(np.intp), u[inside].astype(np.intp)]
    predicted = z[inside]
    seen = observed > 0
    observed_m = observed[seen].astype(np.float64)
    return np.abs(predicted[seen] - observed_m), observed_m


def summarize_errors(
    error_m: NDArray[np.float64], reference_m: NDArray[np.float64]
) -> DepthErrorSummary | None:
    """Summarize absolute errors with matching positive reference depths."""
    if len(error_m) == 0:
        return None
    return DepthErrorSummary(
        pixels=len(error_m),
        median_abs_m=float(np.median(error_m)),
        p90_abs_m=float(np.percentile(error_m, 90)),
        median_relative=float(np.median(error_m / reference_m)),
    )


def _k_matrix(k: CameraIntrinsics) -> NDArray[np.float64]:
    return np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=np.float64)


def _world_to_camera(pose: CameraToWorld) -> NDArray[np.float64]:
    rotation = np.asarray(pose.rotation, dtype=np.float64)
    translation = np.asarray(pose.translation_m, dtype=np.float64)
    return np.column_stack((rotation.T, -rotation.T @ translation))
