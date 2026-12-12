"""Align walk 2 to walk 1 and report object- and geometry-level changes.

Positions are in walk 1's world frame unless marked ``native``. Metric
fields are nominal for unknown-scale maps. Frozen decision constants are
copied into the report separately from the measured object-noise threshold.
"""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ordo.capture import CaptureError, index_capture, read_observation
from ordo.registration import (
    Registration,
    apply,
    estimate_up,
    nearest,
    register_clouds,
    voxel_downsample,
)
from ordo.visibility import DepthSource, VisibilityModel
from ordo.walk_outputs import (
    ADAPTER_ASSUMPTIONS,
    CameraFrame,
    ObjectInstance,
    WalkMap,
    read_inventory,
    read_walk_map,
)

type ObjectStatus = Literal[
    "unchanged", "moved", "added", "missing", "not_observed", "inconclusive"
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ChangeThresholds:
    """Decision constants, fixed before any walk is read.

    These are engineering defaults chosen from expected phone-depth noise and
    object-centroid repeatability; they are not calibrated on real revisits.
    """

    # Registration gate: below this, no object is called moved/added/missing.
    min_fitness: float = 0.30
    max_held_out_rms_cm: float = 5.0
    # Moved iff displacement > max(move_k * uncertainty, min_move_cm).
    move_k: float = 3.0
    # Floor for object-centroid repeatability between independent detections.
    min_move_cm: float = 15.0
    min_structural_matches: int = 5
    structural_p90_multiplier: float = 3.0
    # Same-class instances farther apart than this are not matched.
    match_radius_m: float = 2.0
    # Visibility: a location counts as seen through (free) if at least this
    # many sampled frames of the other walk saw a surface behind it.
    min_free_frames: int = 3
    max_view_range_m: float = 5.0
    surface_tolerance_m: float = 0.10
    # Geometry diff.
    voxel_m: float = 0.10
    min_cluster_voxels: int = 8
    # Points this close to a walk's own fitted floor are floor, not objects.
    floor_band_m: float = 0.06
    # Up to this height, bare floor seen beneath a voxel proves it empty.
    floor_object_height_m: float = 0.5
    # Largest non-transient cluster on a static negative control (the public
    # Stray Scanner sample split into two overlapping ranges with per-frame
    # depth, scripts/change_selftest.py). Re-frozen at 57 (was 44 with the
    # previous method) after the floor-aware diff change and BEFORE the Bonn
    # revisit was re-evaluated. Clusters at or below it are not
    # distinguishable from reconstruction disagreement; flagged, not dropped.
    negative_control_max_voxels: int = 57


THRESHOLDS = ChangeThresholds()
DEFAULT_STRUCTURAL_CLASSES = frozenset(
    {"shelf section", "shelf", "fridge/freezer", "fridge"}
)

_PERSON_CLASSES = frozenset({"person", "people", "pedestrian", "human"})
_NOMINAL_CAMERA_HEIGHT_M = 1.4

_GEOMETRY_METHOD = (
    "Non-floor voxels (beyond floor_band_m of each walk's own fitted floor) "
    "occupied in one aligned walk with no non-floor point of the other walk "
    "within 1.5 voxels, kept only where the other walk saw through that voxel "
    "in >= min_free_frames frames or, up to floor_object_height_m, saw bare "
    "floor directly beneath it; grouped by 26-connectivity. With per-frame "
    "depth, voxels whose last state in their own walk is free are split out "
    "as transient."
)


class ChangeInputError(ValueError):
    """Walk outputs could not be registered or compared."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectChange:
    """One object-level decision with evidence from both walks."""

    status: ObjectStatus
    class_name: str
    reason: str
    walk1: dict[str, object] | None
    walk2: dict[str, object] | None
    displacement_cm: float | None
    threshold_cm: float | None
    uncertainty_cm: float
    observed_by_other_walk_frame_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _ObjectNoise:
    structural_classes: tuple[str, ...]
    count: int
    median_cm: float | None
    p90_cm: float | None
    move_threshold_cm: float
    threshold_source: Literal["measured", "baseline"]
    reason: str


def detect_changes(
    *,
    walk1: Path,
    objects1: Path | None,
    walk2: Path,
    objects2: Path | None,
    output: Path,
    common_frame: bool = False,
    scale_unknown: bool = False,
    capture1: Path | None = None,
    capture2: Path | None = None,
    structural_classes: frozenset[str] = DEFAULT_STRUCTURAL_CLASSES,
) -> dict[str, object]:
    """Write ``change_report.json`` and ``change_report.md``; return the report.

    ``common_frame``: the walks were reconstructed in one frame (joint SfM);
    coarse registration is skipped but held-out validation still runs.
    ``scale_unknown``: map units are not metres (SfM). Both walks are scaled
    by one nominal metres-per-unit factor from a chest-height camera prior
    so the frozen metric thresholds apply, and every length is also
    reported in map units. Nominal metres are not measurements.
    ``capture1``/``capture2``: the walks' capture dirs; their per-frame depth
    replaces the fused-cloud visibility proxy (metric maps only).
    ``structural_classes`` replaces the default anchor labels (case-insensitive,
    ignoring surrounding whitespace; empty disables anchors). These instances
    are omitted from ``objects``. Their matched centroid distances contribute
    to ``objects_noise`` in cm (nominal for SfM); with at least five matches and
    passing registration, three times the p90 can raise the move threshold.

    Raises WalkOutputError for unreadable inputs, ChangeInputError when the
    clouds cannot be registered at all, and OSError for output failures. A
    registration that fails its gate is reported, not raised: every object
    decision then becomes ``inconclusive``. With no objects dirs, only the
    geometry-level change is evaluated and ``objects`` is empty.
    """
    t = THRESHOLDS
    if scale_unknown and (capture1 is not None or capture2 is not None):
        raise ChangeInputError("per-frame depth is metric; not usable with SfM units")
    if scale_unknown and not common_frame:
        # One nominal scale is derived from walk 1 and applied to both walks,
        # which is only valid when both share one SfM model (and so one scale).
        raise ChangeInputError(
            "--scale-unknown needs --common-frame: separate SfM models have "
            "different scales and registration is rigid"
        )
    map1, map2 = read_walk_map(walk1), read_walk_map(walk2)
    inventory1 = read_inventory(objects1) if objects1 is not None else ()
    inventory2 = read_inventory(objects2) if objects2 is not None else ()
    metres_per_unit = 1.0
    try:
        if scale_unknown:
            metres_per_unit = _nominal_metres_per_unit(map1)
            map1, map2 = _scaled(map1, metres_per_unit), _scaled(map2, metres_per_unit)
            inventory1 = _scaled_inventory(inventory1, metres_per_unit)
            inventory2 = _scaled_inventory(inventory2, metres_per_unit)
        up1, up2 = _up(map1), _up(map2)
        registration = register_clouds(
            map2.points_m,
            map1.points_m,
            source_up=up2,
            target_up=up1,
            common_frame=common_frame,
        )
    except ValueError as exc:
        raise ChangeInputError(f"{walk2} -> {walk1}: {exc}") from exc
    held_out_rms = max((f.rms_cm for f in registration.folds), default=math.inf)
    # A common frame is shared by construction (one joint SfM model, or mocap),
    # so fitness only measures how much the two clouds overlap, which density
    # and coverage differences drive. It is reported but gates only an
    # estimated registration; the held-out residual gates both.
    fitness_gated = not common_frame
    registration_ok = (
        not fitness_gated or registration.fitness >= t.min_fitness
    ) and held_out_rms <= t.max_held_out_rms_cm
    transform = registration.source_to_target
    inverse = np.linalg.inv(transform)
    persons1 = tuple(i for i in inventory1 if i.class_name.lower() in _PERSON_CLASSES)
    persons2 = tuple(i for i in inventory2 if i.class_name.lower() in _PERSON_CLASSES)
    inventory1 = tuple(i for i in inventory1 if i not in persons1)
    inventory2 = tuple(i for i in inventory2 if i not in persons2)
    person_spheres = [(np.array(i.centroid_m), i.half_extent_m) for i in persons1] + [
        (apply(transform, np.array([i.centroid_m]))[0], i.half_extent_m)
        for i in persons2
    ]
    cloud2_in_1 = apply(transform, map2.points_m)
    vis1 = VisibilityModel(
        map1.frames,
        map1.points_m,
        max_range_m=t.max_view_range_m,
        depth_of=_depth_source(capture1),
    )
    vis2 = VisibilityModel(
        map2.frames,
        map2.points_m,
        max_range_m=t.max_view_range_m,
        depth_of=_depth_source(capture2),
    )

    changes, noise = _object_changes(
        inventory1,
        inventory2,
        transform=transform,
        inverse=inverse,
        vis1=vis1,
        vis2=vis2,
        registration=registration,
        registration_ok=registration_ok,
        objects1=objects1 or Path(),
        objects2=objects2 or Path(),
        structural_classes=frozenset(
            c.strip().casefold() for c in structural_classes if c.strip()
        ),
    )
    clusters = _geometry_changes(
        map1.points_m,
        cloud2_in_1,
        inverse=inverse,
        up1=up1,
        up2_in_1=transform[:3, :3] @ up2,
        vis1=vis1,
        vis2=vis2,
    )
    for cluster in clusters:
        if cluster.get("transient") is None:
            cluster["transient"] = _transient_reason(
                cluster, up=up1, person_spheres=person_spheres
            )
    summary: dict[str, int] = {}
    for change in changes:
        summary[change.status] = summary.get(change.status, 0) + 1
    record = _registration_record(registration, passed=registration_ok) | {
        "gates": {
            "fitness": f">= {t.min_fitness}"
            if fitness_gated
            else "reported, not gated: common frame",
            "held_out_rms_cm": f"<= {t.max_held_out_rms_cm}",
        },
        "estimated_up": {
            "walk1": up1.round(4).tolist(),
            "walk2": up2.round(4).tolist(),
            "method": "dominant surface-normal axis with least camera-path "
            "variance, fitted per walk; sign +Y if within 30 deg of the Y axis "
            "(ARKit/ARCore convention), else floor-to-camera",
        },
    }
    map_units = "metres" if not scale_unknown else "SfM units (scale unknown)"
    record["map_units"] = map_units
    record["nominal_metres_per_map_unit"] = metres_per_unit
    record["uncertainty_map_units"] = _map_units(
        registration.uncertainty_cm / 100, metres_per_unit
    )
    native = np.array(registration.source_to_target)
    native[:3, 3] /= metres_per_unit
    record["transform_walk2_to_walk1_map_units"] = native.round(6).tolist()
    noise_record = asdict(noise)
    for key, value in (
        ("median", noise.median_cm),
        ("p90", noise.p90_cm),
        ("move_threshold", noise.move_threshold_cm),
    ):
        noise_record[f"{key}_cm"] = None if value is None else round(value, 2)
        noise_record[f"{key}_map_units"] = (
            None if value is None else _map_units(value / 100, metres_per_unit)
        )
    report: dict[str, object] = {
        "schema": "ordo.change_report.v1",
        "frames": "positions are metres in walk 1 native world unless 'native'",
        "inputs": {
            "walk1_map": str(walk1),
            "walk1_objects": str(objects1) if objects1 else None,
            "walk2_map": str(walk2),
            "walk2_objects": str(objects2) if objects2 else None,
            "objects_evaluated": objects1 is not None and objects2 is not None,
            "walk1_points": len(map1.points_m),
            "walk2_points": len(map2.points_m),
            "walk1_frames": len(map1.frames),
            "walk2_frames": len(map2.frames),
            "walk1_instances": len(inventory1),
            "walk2_instances": len(inventory2),
            "default_intrinsics_used": {
                "walk1": map1.used_default_intrinsics,
                "walk2": map2.used_default_intrinsics,
            },
        },
        "units": {
            "map_units": map_units,
            "nominal_metres_per_map_unit": metres_per_unit,
            "basis": "map is metric"
            if not scale_unknown
            else (
                f"NOMINAL: median camera height above the floor set to "
                f"{_NOMINAL_CAMERA_HEIGHT_M} m (chest-worn prior); every *_m / "
                "*_cm field is nominal metres, *_map_units fields are exact"
            ),
            "common_frame": common_frame,
        },
        "transients": {
            "person_instances_excluded": [
                {
                    "walk": walk,
                    "instance_id": i.instance_id,
                    "frame_ids": list(i.frame_ids),
                }
                for walk, group in (("walk1", persons1), ("walk2", persons2))
                for i in group
            ],
            "rule": (
                f"instances of class {sorted(_PERSON_CLASSES)} are not matched; "
                "geometry clusters within a person instance's extent + 0.5 m, or "
                "person-shaped (0.9-2.1 m tall along up, <= 1.0 m wide), are "
                "labelled transient and not counted as scene changes"
            ),
        },
        "adapter_assumptions": list(ADAPTER_ASSUMPTIONS),
        "thresholds": asdict(t),
        "registration": record,
        "summary": summary,
        "objects": [asdict(change) for change in changes],
        "objects_noise": noise_record,
        "geometry_changes": {
            "voxel_m": t.voxel_m,
            "method": _GEOMETRY_METHOD,
            "clusters": clusters,
        },
    }
    markdown = _markdown(
        record=record,
        registration=registration,
        summary=summary,
        changes=changes,
        noise=noise,
        clusters=clusters,
        geometry_method=_GEOMETRY_METHOD,
    )
    _write_report(output, report, markdown=markdown)
    return report


def _depth_source(capture: Path | None) -> DepthSource | None:
    """Per-frame metric depth from a capture dir, or None for the proxy."""
    if capture is None:
        return None
    try:
        index = index_capture(capture)
    except CaptureError as exc:
        raise ChangeInputError(str(exc)) from exc

    def depth_of(frame_id: str) -> NDArray[np.float64] | None:
        if frame_id not in index.depth_paths or frame_id not in index.track.poses:
            return None
        return read_observation(index, frame_id).depth_m

    return depth_of


def _up(walk: WalkMap) -> NDArray[np.float64]:
    if walk.declared_up is not None:
        return np.array(walk.declared_up, dtype=np.float64)
    return estimate_up(walk.points_m, _camera_positions(walk.frames))


def _nominal_metres_per_unit(walk: WalkMap) -> float:
    """Scale making the median camera height above the floor 1.4 m.

    A map that declares +Z up with floor z = 0 is used as declared. Otherwise
    up is estimated on a copy normalised to a 20 m robust extent, so the 5 cm
    working voxels are meaningful whatever the SfM unit is.
    """
    if walk.declared_up is not None:
        up = np.array(walk.declared_up, dtype=np.float64)
        height = float(np.median(_camera_positions(walk.frames) @ up))
        if height <= 0:
            raise ValueError("cannot infer scale: cameras are not above the floor")
        return _NOMINAL_CAMERA_HEIGHT_M / height
    extent = np.percentile(walk.points_m, 95, axis=0) - np.percentile(
        walk.points_m, 5, axis=0
    )
    provisional = 20.0 / max(float(np.linalg.norm(extent)), 1e-9)
    cameras = _camera_positions(walk.frames) * provisional
    up = estimate_up(walk.points_m * provisional, cameras)
    floor = float(np.percentile(walk.points_m * provisional @ up, 2))
    height = float(np.median(cameras @ up)) - floor
    if height <= 0:
        raise ValueError("cannot infer scale: cameras are not above the floor")
    return provisional * _NOMINAL_CAMERA_HEIGHT_M / height


def _scaled(walk: WalkMap, factor: float) -> WalkMap:
    frames: list[CameraFrame] = []
    for frame in walk.frames:
        pose = np.array(frame.camera_to_world)
        pose[:3, 3] *= factor
        pose.setflags(write=False)
        frames.append(replace(frame, camera_to_world=pose))
    points = walk.points_m * factor
    points.setflags(write=False)
    return replace(walk, points_m=points, frames=tuple(frames))


def _scaled_inventory(
    inventory: tuple[ObjectInstance, ...], factor: float
) -> tuple[ObjectInstance, ...]:
    return tuple(
        replace(
            i,
            centroid_m=(
                i.centroid_m[0] * factor,
                i.centroid_m[1] * factor,
                i.centroid_m[2] * factor,
            ),
            half_extent_m=i.half_extent_m * factor,
        )
        for i in inventory
    )


def _map_units(length_m: float, metres_per_unit: float) -> float:
    return round(length_m / metres_per_unit, 6) if math.isfinite(length_m) else math.inf


def _transient_reason(
    cluster: dict[str, object],
    *,
    up: NDArray[np.float64],
    person_spheres: list[tuple[NDArray[np.float64], float]],
) -> str | None:
    centroid = np.array(cluster["centroid_m"], dtype=np.float64)
    for centre, radius in person_spheres:
        if float(np.linalg.norm(centroid - centre)) <= radius + 0.5:
            return "near a detected person"
    corners = np.array([cluster["aabb_min_m"], cluster["aabb_max_m"]], dtype=np.float64)
    span: NDArray[np.float64] = corners[1] - corners[0]
    along_up = float(span @ up)
    height = abs(along_up)
    width = float(np.linalg.norm(span - along_up * up))
    if 0.9 <= height <= 2.1 and width <= 1.0:
        return "person-shaped (0.9-2.1 m tall, <= 1.0 m wide)"
    return None


def _camera_positions(frames: tuple[CameraFrame, ...]) -> NDArray[np.float64]:
    return np.array([frame.camera_to_world[:3, 3] for frame in frames])


def _registration_record(
    registration: Registration, *, passed: bool
) -> dict[str, object]:
    matrix = registration.source_to_target
    return {
        "status": "pass" if passed else "fail",
        "direction": "p_walk1 = R @ p_walk2 + t",
        "method": (
            "level both clouds by their estimated up vectors, top-down yaw search about up (2 deg, refined 0.5 deg) with FFT "
            "translation correlation and vertical histogram offset, then "
            "point-to-plane ICP on 5 cm voxels (gates 40/20/10/5 cm)"
        ),
        "transform_walk2_to_walk1": matrix.round(6).tolist(),
        "yaw_deg": round(registration.yaw_deg, 3),
        "translation_m": matrix[:3, 3].round(4).tolist(),
        "fitness": round(registration.fitness, 4),
        "inlier_rmse_cm": round(registration.inlier_rmse_cm, 2),
        "point_to_plane_rmse_cm": round(registration.point_to_plane_rmse_cm, 2),
        "coarse": {
            "yaw_deg": round(registration.coarse_yaw_deg, 2),
            "score": round(registration.coarse_score, 2),
        },
        "held_out": {
            "method": (
                "2-fold spatial checkerboard (1 m XZ tiles): refit on one "
                "parity of both clouds from the coarse estimate, score "
                "point-to-plane residuals on the other parity"
            ),
            "folds": [asdict(fold) for fold in registration.folds],
        },
        "uncertainty_cm": round(registration.uncertainty_cm, 2),
        "rejected_icp_update_cm": None
        if registration.rejected_icp_update_cm is None
        else round(registration.rejected_icp_update_cm, 2),
        "common_frame_suspicious": registration.rejected_icp_update_cm is not None
        and registration.rejected_icp_update_cm > registration.uncertainty_cm,
        "uncertainty_definition": (
            "max held-out RMS + max fold-vs-full transform disagreement over "
            "the overlap bounding box; conservative, not calibrated"
        ),
    }


def _object_changes(
    inventory1: tuple[ObjectInstance, ...],
    inventory2: tuple[ObjectInstance, ...],
    *,
    transform: NDArray[np.float64],
    inverse: NDArray[np.float64],
    vis1: VisibilityModel,
    vis2: VisibilityModel,
    registration: Registration,
    registration_ok: bool,
    objects1: Path,
    objects2: Path,
    structural_classes: frozenset[str],
) -> tuple[list[ObjectChange], _ObjectNoise]:
    t = THRESHOLDS
    uncertainty = registration.uncertainty_cm
    threshold = max(t.move_k * uncertainty, t.min_move_cm)
    centroids1: NDArray[np.float64] = np.array(
        [i.centroid_m for i in inventory1], dtype=np.float64
    ).reshape(-1, 3)
    native2 = np.array([i.centroid_m for i in inventory2]).reshape(-1, 3)
    centroids2 = apply(transform, native2)
    pairs = _match(inventory1, inventory2, centroids1, centroids2)
    structural1, structural2 = (
        {
            i
            for i, item in enumerate(group)
            if item.class_name.strip().casefold() in structural_classes
        }
        for group in (inventory1, inventory2)
    )
    displacements: dict[tuple[int, int], float] = {}
    for i, j in pairs:
        offset: NDArray[np.float64] = centroids2[j] - centroids1[i]
        displacements[i, j] = float(np.linalg.norm(offset)) * 100
    samples = [d for (i, _), d in displacements.items() if i in structural1]
    median = float(np.median(samples)) if samples else None
    p90 = float(np.percentile(samples, 90)) if samples else None
    source: Literal["measured", "baseline"] = "baseline"
    if len(samples) < t.min_structural_matches:
        reason = f"fewer than {t.min_structural_matches} structural matches; baseline threshold retained"
    elif not registration_ok:
        reason = (
            "registration failed its gate; structural displacements are diagnostic only"
        )
    else:
        assert p90 is not None
        threshold = max(threshold, t.structural_p90_multiplier * p90)
        source = "measured"
        reason = (
            f"max(baseline threshold, {t.structural_p90_multiplier:g} × structural p90)"
        )
    noise = _ObjectNoise(
        structural_classes=tuple(sorted(structural_classes)),
        count=len(samples),
        median_cm=median,
        p90_cm=p90,
        move_threshold_cm=threshold,
        threshold_source=source,
        reason=reason,
    )
    changes: list[ObjectChange] = []
    for (i, j), displacement in displacements.items():
        if i in structural1:
            continue
        if not registration_ok:
            status: ObjectStatus = "inconclusive"
            reason = "registration failed its gate; displacement not interpretable"
        elif displacement > threshold:
            status, reason = "moved", "matched by class; displacement exceeds threshold"
        else:
            status, reason = (
                "unchanged",
                "matched by class; displacement within threshold",
            )
        changes.append(
            ObjectChange(
                status=status,
                class_name=inventory1[i].class_name,
                reason=reason,
                walk1=_instance_record(inventory1[i], centroids1[i], objects1),
                walk2=_instance_record(
                    inventory2[j], centroids2[j], objects2, native=native2[j]
                ),
                displacement_cm=round(displacement, 2),
                threshold_cm=round(threshold, 2),
                uncertainty_cm=round(uncertainty, 2),
                observed_by_other_walk_frame_ids=(),
            )
        )
    decided1 = structural1 | {i for i, _ in pairs}
    decided2 = structural2 | {j for _, j in pairs}
    lonely1 = [i for i in range(len(inventory1)) if i not in decided1]
    lonely2 = [j for j in range(len(inventory2)) if j not in decided2]
    if lonely1:
        # Where did walk 2 look? Query walk-1 locations in walk-2's frame.
        query = apply(inverse, centroids1[lonely1])
        band = np.array(
            [t.surface_tolerance_m + inventory1[i].half_extent_m for i in lonely1]
        )
        seen = vis2.query(query, tolerance_m=band)
        for k, i in enumerate(lonely1):
            status, reason = _absence(
                seen.free[k], seen.occupied[k], "missing", "walk 2", registration_ok
            )
            changes.append(
                ObjectChange(
                    status=status,
                    class_name=inventory1[i].class_name,
                    reason=reason,
                    walk1=_instance_record(inventory1[i], centroids1[i], objects1),
                    walk2=None,
                    displacement_cm=None,
                    threshold_cm=None,
                    uncertainty_cm=round(uncertainty, 2),
                    observed_by_other_walk_frame_ids=seen.free[k] or seen.occupied[k],
                )
            )
    if lonely2:
        band = np.array(
            [t.surface_tolerance_m + inventory2[j].half_extent_m for j in lonely2]
        )
        seen = vis1.query(centroids2[lonely2], tolerance_m=band)
        for k, j in enumerate(lonely2):
            status, reason = _absence(
                seen.free[k], seen.occupied[k], "added", "walk 1", registration_ok
            )
            changes.append(
                ObjectChange(
                    status=status,
                    class_name=inventory2[j].class_name,
                    reason=reason,
                    walk1=None,
                    walk2=_instance_record(
                        inventory2[j], centroids2[j], objects2, native=native2[j]
                    ),
                    displacement_cm=None,
                    threshold_cm=None,
                    uncertainty_cm=round(uncertainty, 2),
                    observed_by_other_walk_frame_ids=seen.free[k] or seen.occupied[k],
                )
            )
    return changes, noise


def _absence(
    free: tuple[str, ...],
    occupied: tuple[str, ...],
    verdict: Literal["missing", "added"],
    other: str,
    registration_ok: bool,
) -> tuple[ObjectStatus, str]:
    """Unseen is not absent: require the other walk to have seen through the spot."""
    if not registration_ok:
        return "inconclusive", "registration failed its gate"
    if len(free) >= THRESHOLDS.min_free_frames and len(free) > len(occupied):
        return (
            verdict,
            f"no same-class match; {other} saw through this location in {len(free)} frames",
        )
    if len(occupied) >= THRESHOLDS.min_free_frames:
        return "inconclusive", (
            f"no same-class match, but {other} saw a surface here in {len(occupied)} "
            "frames: likely a detection miss or class change"
        )
    return (
        "not_observed",
        f"{other} did not observe this location ({len(free)} see-through frames)",
    )


def _match(
    inventory1: tuple[ObjectInstance, ...],
    inventory2: tuple[ObjectInstance, ...],
    centroids1: NDArray[np.float64],
    centroids2: NDArray[np.float64],
) -> list[tuple[int, int]]:
    """Minimum-total-distance one-to-one matching within each class, gated."""
    pairs: list[tuple[int, int]] = []
    classes = {i.class_name for i in inventory1} & {i.class_name for i in inventory2}
    for name in sorted(classes):
        rows = [i for i, item in enumerate(inventory1) if item.class_name == name]
        cols = [j for j, item in enumerate(inventory2) if item.class_name == name]
        cost = np.linalg.norm(
            centroids1[rows][:, None] - centroids2[cols][None], axis=2
        )
        gated = np.where(cost <= THRESHOLDS.match_radius_m, cost, 1e6)
        for r, c in zip(*linear_sum_assignment(gated), strict=True):
            if gated[r, c] < 1e6:
                pairs.append((rows[int(r)], cols[int(c)]))
    return pairs


def _instance_record(
    instance: ObjectInstance,
    centroid_walk1: NDArray[np.float64],
    objects_dir: Path,
    *,
    native: NDArray[np.float64] | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "instance_id": instance.instance_id,
        "centroid_m": np.round(centroid_walk1, 4).tolist(),
        "frame_ids": list(instance.frame_ids),
        "evidence_frames": [
            str(objects_dir / path) for path in instance.evidence_paths
        ],
    }
    if native is not None:
        record["centroid_native_m"] = np.round(native, 4).tolist()
    return record


def _floor_height(points: NDArray[np.float64], up: NDArray[np.float64]) -> float:
    """Height along ``up`` of the densest 1 cm layer in the lowest 0.5 m."""
    heights = points @ up
    low = float(np.percentile(heights, 0.5))
    counts, edges = np.histogram(heights, bins=np.arange(low, low + 0.5, 0.01))
    peak = int(np.argmax(counts))
    centre = (edges[peak] + edges[peak + 1]) / 2
    near = heights[np.abs(heights - centre) <= 0.03]
    return float(np.median(near)) if len(near) else centre


def _geometry_changes(
    cloud1: NDArray[np.float64],
    cloud2_in_1: NDArray[np.float64],
    *,
    inverse: NDArray[np.float64],
    up1: NDArray[np.float64],
    up2_in_1: NDArray[np.float64],
    vis1: VisibilityModel,
    vis2: VisibilityModel,
) -> list[dict[str, object]]:
    """Voxel change between aligned walks, in walk 1's frame.

    Floor points (within ``floor_band_m`` of each walk's own fitted floor) are
    left out of the comparison, so an object standing on the floor is not
    absorbed by the other walk's floor. A candidate voxel counts as changed
    if the other walk saw through it, or, within ``floor_object_height_m`` of
    the floor, if the other walk saw bare floor directly beneath it. With
    per-frame depth for the voxel's own walk, a voxel whose last observed
    state in that walk is free (a person who walked off) is split out as
    transient.
    """
    t = THRESHOLDS
    floor1 = _floor_height(cloud1, up1)
    floor2 = _floor_height(cloud2_in_1, up2_in_1)
    is_floor1 = np.abs(cloud1 @ up1 - floor1) <= t.floor_band_m
    is_floor2 = np.abs(cloud2_in_1 @ up2_in_1 - floor2) <= t.floor_band_m
    voxels1 = voxel_downsample(cloud1[~is_floor1], voxel_m=t.voxel_m)
    voxels2 = voxel_downsample(cloud2_in_1[~is_floor2], voxel_m=t.voxel_m)
    if len(voxels1) == 0 or len(voxels2) == 0:
        return []
    radius = 1.5 * t.voxel_m
    only1 = voxels1[
        ~np.isfinite(nearest(cKDTree(voxels2), voxels1, max_distance_m=radius)[0])
    ]
    only2 = voxels2[
        ~np.isfinite(nearest(cKDTree(voxels1), voxels2, max_distance_m=radius)[0])
    ]
    # Tolerance of 2 voxels so the surface itself is not counted as free.
    free2, occupied2 = vis2.counts(apply(inverse, only1), tolerance_m=2 * t.voxel_m)
    free1, occupied1 = vis1.counts(only2, tolerance_m=2 * t.voxel_m)
    seen_through2 = (free2 >= t.min_free_frames) & (free2 > occupied2)
    seen_through1 = (free1 >= t.min_free_frames) & (free1 > occupied1)
    bare2 = _bare_floor_beneath(
        only1,
        floor_points=cloud2_in_1[is_floor2],
        up=up1,
        floor=floor1,
        other_floor=float(np.median(cloud2_in_1[is_floor2] @ up1))
        if is_floor2.any()
        else floor1,
    )
    bare1 = _bare_floor_beneath(
        only2,
        floor_points=cloud1[is_floor1],
        up=up2_in_1,
        floor=floor2,
        other_floor=float(np.median(cloud1[is_floor1] @ up2_in_1))
        if is_floor1.any()
        else floor2,
    )
    disappeared = only1[seen_through2 | bare2]
    appeared = only2[seen_through1 | bare1]
    clusters: list[dict[str, object]] = []
    for points, own, to_own, kind in (
        (disappeared, vis1, np.eye(4), "disappeared_since_walk1"),
        (appeared, vis2, inverse, "appeared_in_walk2"),
    ):
        if own.per_frame_depth and len(points):
            last = own.final_state(apply(to_own, points), tolerance_m=t.voxel_m)
            ended_free = last == 0
            clusters += _clusters(points[~ended_free], kind)
            for cluster in _clusters(points[ended_free], kind):
                cluster["transient"] = (
                    "last seen free in its own walk (moved away during the walk)"
                )
                clusters.append(cluster)
        else:
            clusters += _clusters(points, kind)
    clusters.sort(key=lambda c: -int(str(c["voxels"])))
    return clusters


def _bare_floor_beneath(
    voxels: NDArray[np.float64],
    *,
    floor_points: NDArray[np.float64],
    up: NDArray[np.float64],
    floor: float,
    other_floor: float,
) -> NDArray[np.bool_]:
    """Low voxels whose footprint the other walk saw as bare floor.

    Height is measured from the voxel's own walk's floor; the footprint is
    dropped onto the other walk's floor, since the two fitted floors can sit
    centimetres apart after alignment.
    """
    t = THRESHOLDS
    height = voxels @ up - floor
    low = (height > t.floor_band_m) & (height <= t.floor_object_height_m)
    result = np.zeros(len(voxels), dtype=bool)
    if not low.any() or len(floor_points) == 0:
        return result
    footprint = voxels[low] - np.outer(voxels[low] @ up - other_floor, up)
    distance, _ = nearest(
        cKDTree(floor_points), footprint, max_distance_m=t.voxel_m / 2
    )
    result[np.flatnonzero(low)] = np.isfinite(distance)
    return result


def _clusters(points: NDArray[np.float64], kind: str) -> list[dict[str, object]]:
    t = THRESHOLDS
    if len(points) == 0:
        return []
    keys = np.floor(points / t.voxel_m).astype(np.int64)
    low = keys.min(axis=0)
    grid = np.zeros(tuple(keys.max(axis=0) - low + 1), dtype=bool)
    grid[tuple((keys - low).T)] = True
    labels, count = label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    point_labels = labels[tuple((keys - low).T)]
    out: list[dict[str, object]] = []
    for index in range(1, int(count) + 1):
        members = points[point_labels == index]
        if len(members) < t.min_cluster_voxels:
            continue
        out.append(
            {
                "kind": kind,
                "voxels": len(members),
                "volume_m3": round(len(members) * t.voxel_m**3, 4),
                "above_negative_control": len(members) > t.negative_control_max_voxels,
                "centroid_m": members.mean(axis=0).round(3).tolist(),
                "aabb_min_m": members.min(axis=0).round(3).tolist(),
                "aabb_max_m": members.max(axis=0).round(3).tolist(),
            }
        )
    return out


def _write_report(output: Path, report: dict[str, object], *, markdown: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        json_path = Path(staging) / "change_report.json"
        md_path = Path(staging) / "change_report.md"
        json_path.write_text(
            json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(markdown, encoding="utf-8")
        json_path.replace(output / json_path.name)
        md_path.replace(output / md_path.name)


def _json_safe(value: object) -> object:
    """Non-finite floats (e.g. an unscorable fold) become null in JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        items = cast(dict[object, object], value)
        return {str(k): _json_safe(v) for k, v in items.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in cast(list[object], value)]
    return value


def _markdown(
    *,
    record: dict[str, object],
    registration: Registration,
    summary: dict[str, int],
    changes: list[ObjectChange],
    noise: _ObjectNoise,
    clusters: list[dict[str, object]],
    geometry_method: str,
) -> str:
    lines = [
        "# Change report: walk 2 vs walk 1",
        "",
        "Positions are in walk 1's world frame. Frozen decision constants are "
        "listed under `thresholds` in the JSON.",
        "",
        f"Map units: **{record['map_units']}**; metres per map unit "
        f"{record['nominal_metres_per_map_unit']} (nominal unless the map is metric).",
        "",
        "## Registration",
        "",
        f"- Status: **{record['status']}**",
        f"- Estimated up vectors: {record['estimated_up']}",
        f"- Yaw about gravity {record['yaw_deg']} deg; walk2-to-walk1 transform "
        f"{record['transform_walk2_to_walk1']}",
        f"- Fitness {record['fitness']}, inlier RMSE {record['inlier_rmse_cm']} cm, "
        f"point-to-plane RMSE {record['point_to_plane_rmse_cm']} cm",
        f"- Registration uncertainty: **{_fmt(registration.uncertainty_cm)} cm** "
        f"= {record['uncertainty_map_units']} map units "
        f"({record['uncertainty_definition']})",
        f"- Common frame: ICP update rejected (kept identity): "
        f"{record['rejected_icp_update_cm']} cm; suspicious (update > "
        f"uncertainty): {record['common_frame_suspicious']}",
        "",
        "| held-out fold | points | median cm | RMS cm | p90 cm | "
        "transform disagreement cm |",
        "|---|---|---|---|---|---|",
    ]
    for fold in registration.folds:
        lines.append(
            f"| fit parity {fold.fit_parity} | {fold.held_out_points} | "
            f"{_fmt(fold.median_cm)} | {_fmt(fold.rms_cm)} | {_fmt(fold.p90_cm)} | "
            f"{_fmt(fold.transform_disagreement_cm)} |"
        )
    lines += [
        "",
        "## Thresholds (frozen)",
        "",
        "```json",
        json.dumps(asdict(THRESHOLDS), indent=2),
        "```",
        "",
        "## Objects",
        "",
        f"Structural classes (excluded from decisions): {', '.join(noise.structural_classes) or 'none'}.",
        f"Localisation noise: {noise.count} matches, median {_fmt(noise.median_cm)} cm, "
        f"p90 {_fmt(noise.p90_cm)} cm (nominal for SfM).",
        f"Move threshold: {_fmt(noise.move_threshold_cm)} cm ({noise.threshold_source}; {noise.reason}).",
        "",
        f"Summary: {json.dumps(summary)}",
        "",
        "| status | class | walk 1 id | walk 2 id | displacement cm | "
        "threshold cm | reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for change in changes:
        w1 = change.walk1["instance_id"] if change.walk1 else "-"
        w2 = change.walk2["instance_id"] if change.walk2 else "-"
        lines.append(
            f"| {change.status} | {change.class_name} | {w1} | {w2} | "
            f"{_fmt(change.displacement_cm)} | {_fmt(change.threshold_cm)} | "
            f"{change.reason} |"
        )
    lines += ["", "### Evidence", ""]
    for change in changes:
        if change.status == "unchanged":
            continue
        lines.append(f"- **{change.status}** {change.class_name}")
        for walk, instance in (("walk1", change.walk1), ("walk2", change.walk2)):
            if instance is not None:
                lines.append(
                    f"  - {walk}: `{instance['instance_id']}` at "
                    f"{instance['centroid_m']} m; frames {instance['frame_ids']}; "
                    f"evidence {instance['evidence_frames']}"
                )
        if change.observed_by_other_walk_frame_ids:
            lines.append(
                "  - other walk's frames observing the location: "
                f"{list(change.observed_by_other_walk_frame_ids[:10])}"
            )
    lines += [
        "",
        "## Geometry changes (mutually observed space)",
        "",
        geometry_method,
        "",
        "| kind | voxels | above negative control | transient | volume m3 | "
        "centroid m |",
        "|---|---|---|---|---|---|",
    ]
    for cluster in clusters:
        lines.append(
            f"| {cluster['kind']} | {cluster['voxels']} | "
            f"{cluster['above_negative_control']} | {cluster.get('transient')} | "
            f"{cluster['volume_m3']} | "
            f"{cluster['centroid_m']} |"
        )
    return "\n".join(lines) + "\n"


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return "inf" if not math.isfinite(value) else f"{value:.2f}"
    return "-" if value is None else str(value)
