"""Fixed evidence recipe for the pinned 8653a2142b sample (not capture discovery)."""

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ordo.capture import CaptureError, DepthObservation, FrameId, Vector3

SAMPLE_DIRECTORY = "8653a2142b"
_WALL_LIMIT_CM = 5.0
_FEATURE_LIMIT_CM = 10.0
_BASELINE_MIN_CM = 10.0

type Status = Literal["pass", "fail", "inconclusive"]
type Window = tuple[int, int, int, int]  # left, top, right, bottom (exclusive ends)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Selection:
    frame_id: FrameId
    wall_uvuv: Window
    feature_uv: tuple[int, int] | None = None


# During this sweep the broad, uninterrupted wall is in view. The windows
# cover its same interior region as the camera moves; avoid the foreground
# returns near the edge. None of these views establishes a distinct point
# match on the wall, and the changing foreground silhouettes are not accepted.
_SELECTIONS = (
    _Selection(frame_id="000220", wall_uvuv=(102, 70, 142, 110)),
    _Selection(frame_id="000225", wall_uvuv=(95, 105, 132, 144)),
    _Selection(frame_id="000230", wall_uvuv=(85, 122, 123, 161)),
)
SAMPLE_FRAME_IDS = frozenset(selection.frame_id for selection in _SELECTIONS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ProjectedView:
    """Borrow a validated observation and its XYZ projection in nonzero raster order.

    Evidence evaluation neither mutates nor retains the arrays.
    """

    observation: DepthObservation
    world_xyz_m: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class PatchMeasurements:
    """One fixed depth window evaluated in the reference wall's basis."""

    frame_id: FrameId
    window_uvuv: Window
    baseline_cm: float
    valid_points: int
    omitted_zero_depth: int
    median_cm: float | None
    p90_cm: float | None
    tangent_bounds_m: tuple[float, float, float, float] | None
    status: Status | None  # Reference residuals describe the fit, not a gate.


@dataclass(frozen=True, slots=True, kw_only=True)
class WallReport:
    """Reference-only fit and independent wall residuals, or reason for no verdict."""

    status: Status
    method: str
    max_held_out_p90_cm: float
    min_baseline_cm: float
    reference: PatchMeasurements
    held_out: tuple[PatchMeasurements, ...]
    plane_origin_m: Vector3 | None
    unit_normal: Vector3 | None
    tangent_axes: tuple[Vector3, Vector3] | None
    common_tangent_extent_m: tuple[float, float] | None
    reason: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureMeasurement:
    """Recorded depth at one independently identified feature pixel, when available."""

    frame_id: FrameId
    pixel_uv: tuple[int, int] | None
    valid_points: int
    world_m: Vector3 | None


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureDistance:
    """Distance between two observed positions of the same static feature."""

    frame_ids: tuple[FrameId, FrameId]
    distance_cm: float


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureReport:
    """Independent static-feature gate; null measurements are not evidence."""

    status: Status
    method: str
    max_allowed_separation_cm: float
    observations: tuple[FeatureMeasurement, ...]
    pairwise_distances: tuple[FeatureDistance, ...]
    max_pairwise_separation_cm: float | None
    reason: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SampleReport:
    """Both geometric gates for one invocation of the sample recipe."""

    status: Status
    recipe: str
    wall: WallReport
    feature: FeatureReport


@dataclass(frozen=True, slots=True, kw_only=True)
class _Patch:
    selection: _Selection
    world_xyz_m: NDArray[np.float64]
    baseline_cm: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Plane:
    origin_m: NDArray[np.float64]
    normal: NDArray[np.float64]
    tangents: NDArray[np.float64]


def evaluate_sample(views: dict[FrameId, ProjectedView]) -> SampleReport:
    """Evaluate the three fixed views without refitting or moving held-out points.

    Uses 256×192 depth rasters, native world metres and the recorded poses.
    Raises CaptureError on a missing required frame or wrong raster; returns
    an inconclusive gate when required geometric evidence is insufficient.
    """
    missing = SAMPLE_FRAME_IDS.difference(views)
    if missing:
        names = ", ".join(f"depth/{frame}.png" for frame in sorted(missing))
        raise CaptureError(
            f"{SAMPLE_DIRECTORY}: missing required sample frame files: {names}"
        )
    ref_centre_m = views[
        _SELECTIONS[0].frame_id
    ].observation.camera_to_world.translation_m
    patches: list[_Patch] = []
    features: list[FeatureMeasurement] = []
    for selection in _SELECTIONS:
        view = views[selection.frame_id]
        depth_m = view.observation.depth_m
        if depth_m.shape != (192, 256):
            raise CaptureError(
                f"{SAMPLE_DIRECTORY}/depth/{selection.frame_id}.png: frame "
                f"{selection.frame_id}: expected the sample's 256×192 depth raster"
            )
        rows, cols = np.nonzero(depth_m)
        left, top, right, bottom = selection.wall_uvuv
        mask = (cols >= left) & (cols < right) & (rows >= top) & (rows < bottom)
        centre_m = np.asarray(view.observation.camera_to_world.translation_m)
        patches.append(
            _Patch(
                selection=selection,
                world_xyz_m=view.world_xyz_m[mask],
                baseline_cm=100.0 * float(np.linalg.norm(centre_m - ref_centre_m)),
            )
        )
        xyz_m = None
        if selection.feature_uv is not None:
            u, v = selection.feature_uv
            points = view.world_xyz_m[(cols == u) & (rows == v)]
            if len(points) == 1:
                xyz_m = _vector3(points[0])
        features.append(
            FeatureMeasurement(
                frame_id=selection.frame_id,
                pixel_uv=selection.feature_uv,
                valid_points=int(xyz_m is not None),
                world_m=xyz_m,
            )
        )
    wall = _measure_wall(patches)
    feature = _measure_feature(tuple(features))
    gates = (wall.status, feature.status)
    status: Status = (
        "fail"
        if "fail" in gates
        else "inconclusive"
        if "inconclusive" in gates
        else "pass"
    )
    return SampleReport(
        status=status, recipe=SAMPLE_DIRECTORY, wall=wall, feature=feature
    )


def _vector3(xyz: NDArray[np.float64]) -> Vector3:
    return float(xyz[0]), float(xyz[1]), float(xyz[2])


def _fit_reference_plane(points: NDArray[np.float64]) -> _Plane | None:
    if len(points) < 3:
        return None
    centre = points.mean(axis=0)
    centred = points - centre
    _, singular, axes = np.linalg.svd(centred, full_matrices=False)
    if singular[1] <= singular[0] * np.finfo(np.float64).eps * len(points):
        return None
    return _Plane(origin_m=centre, normal=axes[2], tangents=axes[:2])


def _patch_measurements(
    patch: _Patch, *, plane: _Plane | None, held_out: bool
) -> PatchMeasurements:
    points = patch.world_xyz_m
    left, top, right, bottom = patch.selection.wall_uvuv
    median_cm = p90_cm = None
    bounds = None
    status: Status | None = "inconclusive" if held_out else None
    if plane is not None and len(points) >= 3:
        offsets = points - plane.origin_m
        distances_cm = 100.0 * np.abs(offsets @ plane.normal)
        median_cm = float(np.median(distances_cm))
        p90_cm = float(np.percentile(distances_cm, 90))
        a, b = (offsets @ plane.tangents.T).T
        bounds = (float(a.min()), float(b.min()), float(a.max()), float(b.max()))
        if held_out:
            status = "pass" if p90_cm <= _WALL_LIMIT_CM else "fail"
    return PatchMeasurements(
        frame_id=patch.selection.frame_id,
        window_uvuv=patch.selection.wall_uvuv,
        baseline_cm=patch.baseline_cm,
        valid_points=len(points),
        omitted_zero_depth=(right - left) * (bottom - top) - len(points),
        median_cm=median_cm,
        p90_cm=p90_cm,
        tangent_bounds_m=bounds,
        status=status,
    )


def _measure_wall(patches: list[_Patch]) -> WallReport:
    plane = _fit_reference_plane(patches[0].world_xyz_m)
    reference = _patch_measurements(patches[0], plane=plane, held_out=False)
    held_out = tuple(
        _patch_measurements(patch, plane=plane, held_out=True) for patch in patches[1:]
    )
    bounds = [view.tangent_bounds_m for view in (reference, *held_out)]
    common_extent = None
    if all(bound is not None for bound in bounds):
        available = [bound for bound in bounds if bound is not None]
        common_extent = (
            max(0.0, min(b[2] for b in available) - max(b[0] for b in available)),
            max(0.0, min(b[3] for b in available) - max(b[1] for b in available)),
        )
    reason = None
    status: Status = "inconclusive"
    if plane is None:
        reason = "Reference wall window lacks noncollinear valid depth."
    elif common_extent is None or min(common_extent) <= 0:
        reason = "Wall windows lack measurable common tangential coverage."
    elif max(view.baseline_cm for view in held_out) < _BASELINE_MIN_CM:
        reason = "No held-out camera centre meets the minimum baseline."
    else:
        status = "fail" if any(view.status == "fail" for view in held_out) else "pass"
    return WallReport(
        status=status,
        method="Orthogonal least squares (SVD) on reference only; absolute distances in fixed held-out windows. "
        "Coverage uses bounding boxes in the reference plane's tangent axes, not additional refits.",
        max_held_out_p90_cm=_WALL_LIMIT_CM,
        min_baseline_cm=_BASELINE_MIN_CM,
        reference=reference,
        held_out=held_out,
        plane_origin_m=_vector3(plane.origin_m) if plane is not None else None,
        unit_normal=_vector3(plane.normal) if plane is not None else None,
        tangent_axes=(_vector3(plane.tangents[0]), _vector3(plane.tangents[1]))
        if plane is not None
        else None,
        common_tangent_extent_m=common_extent,
        reason=reason,
    )


def _measure_feature(observations: tuple[FeatureMeasurement, ...]) -> FeatureReport:
    distances = tuple(
        FeatureDistance(
            frame_ids=(a.frame_id, b.frame_id),
            distance_cm=100.0
            * np.linalg.norm(
                np.subtract(a.world_m, b.world_m),
            ).item(),
        )
        for a, b in combinations(observations, 2)
        if a.world_m is not None and b.world_m is not None
    )
    maximum = None
    status: Status = "inconclusive"
    reason = None
    if any(o.pixel_uv is None for o in observations):
        reason = "No distinct shared static point established in all three wall views; no correspondences assigned."
    elif any(o.world_m is None for o in observations):
        reason = "At least one identified feature pixel has no valid depth."
    else:
        maximum = max(pair.distance_cm for pair in distances)
        status = "pass" if maximum <= _FEATURE_LIMIT_CM else "fail"
    return FeatureReport(
        status=status,
        method="Euclidean separation of independently identified depth pixels in world metres, reported in cm.",
        max_allowed_separation_cm=_FEATURE_LIMIT_CM,
        observations=observations,
        pairwise_distances=distances,
        max_pairwise_separation_cm=maximum,
        reason=reason,
    )
