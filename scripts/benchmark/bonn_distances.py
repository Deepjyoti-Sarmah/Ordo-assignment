#!/usr/bin/env python3
"""Map-versus-laser distances between planar features of the Bonn room (method: laser_scan).

Every feature is a plane fitted independently in each cloud inside the same frozen
laser-frame box (``scripts/benchmark/bonn_distance_features.json``), or a corner
solved from three such planes. Nothing is copied between clouds and nothing is
registered: both maps are already in the laser frame through the publisher's pose
chain, so a distance may pair a feature from the "before" map with one from the
"after" map; each row says which maps it uses.

Distances:

- ``plane_separation``: the two planes are intersected with the line through the
  frozen anchor point along their mean normal; the distance is the gap between the
  two intersections. The same anchor is used for laser and map, so a tilted map
  plane is measured where the laser one is.
- ``corner_corner``: Euclidean distance between two three-plane corners.

Plane fit: RANSAC on at most ``ransac_max_points`` points (fixed seed), then
least-squares refits on all box points within the threshold. A feature is
``poorly_supported`` (and every distance using it ``blocked``) when it has fewer
than ``min_inliers`` inliers, an inlier fraction below ``min_inlier_fraction``, or a
map normal more than ``max_normal_angle_to_laser_deg`` from the laser normal.

    uv run --locked python scripts/benchmark/bonn_distances.py \
        --laser-xyz laser_xyz_f32.npy --before-map before/cloud.ply \
        --after-map after/cloud.ply \
        --features scripts/benchmark/bonn_distance_features.json --output distances.json

``--laser-xyz`` is a float32 (N, 3) .npy of the section PLY's x y z in metres; it is
memory-mapped and read in chunks, keeping every ``laser_stride``-th point.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Vec3 = tuple[float, float, float]
MapName = Literal["before", "after"]
DistanceKind = Literal["plane_separation", "corner_corner"]
LASER_CHUNK_ROWS = 4_000_000


class FeatureSpecError(ValueError):
    """The features JSON does not match the documented schema."""


@dataclass(frozen=True, slots=True)
class FitParams:
    laser_stride: int
    ransac_threshold_m: float
    ransac_iterations: int
    ransac_max_points: int
    refit_rounds: int
    seed: int
    min_inliers: int
    min_inlier_fraction: float
    max_normal_angle_to_laser_deg: float
    max_pair_angle_deg: float
    max_corner_condition: float


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned laser-frame box, metres, inclusive bounds."""

    low: Vec3
    high: Vec3


@dataclass(frozen=True, slots=True)
class FeatureRef:
    feature: str
    map: MapName


@dataclass(frozen=True, slots=True)
class DistanceSpec:
    id: str
    kind: DistanceKind
    a: FeatureRef
    b: FeatureRef
    anchor_xyz_m: Vec3 | None
    note: str


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    params: FitParams
    planes: Mapping[str, Box]
    corners: Mapping[str, tuple[str, str, str]]
    distances: Sequence[DistanceSpec]


@dataclass(frozen=True, slots=True)
class PlaneFit:
    """Plane ``normal · x = offset_m`` with a unit normal whose largest component is positive."""

    normal: Vec3
    offset_m: float
    rms_m: float
    inliers: int
    points_in_box: int

    @property
    def inlier_fraction(self) -> float:
        return self.inliers / self.points_in_box if self.points_in_box else 0.0


# --- JSON seam -------------------------------------------------------------------


def _mapping(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise FeatureSpecError(f"{where}: expected an object")
    # isinstance narrows to dict[Unknown, Unknown]; decoded JSON values are plain objects.
    items: dict[object, object] = value  # pyright: ignore[reportUnknownVariableType]
    return {str(k): v for k, v in items.items()}


def _sequence(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise FeatureSpecError(f"{where}: expected a list")
    items: list[object] = value  # pyright: ignore[reportUnknownVariableType]
    return list(items)


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FeatureSpecError(f"{where}: expected a number")
    if not math.isfinite(value):
        raise FeatureSpecError(f"{where}: expected a finite number")
    return float(value)


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureSpecError(f"{where}: expected an integer")
    return value


def _vec3(value: object, where: str) -> Vec3:
    items = _sequence(value, where)
    if len(items) != 3:
        raise FeatureSpecError(f"{where}: expected 3 numbers")
    return (
        _number(items[0], where),
        _number(items[1], where),
        _number(items[2], where),
    )


def _ref(value: object, where: str) -> FeatureRef:
    raw = _mapping(value, where)
    feature, map_name = raw.get("feature"), raw.get("map")
    if not isinstance(feature, str):
        raise FeatureSpecError(f"{where}.feature: expected a string")
    if map_name == "before":
        return FeatureRef(feature, "before")
    if map_name == "after":
        return FeatureRef(feature, "after")
    raise FeatureSpecError(f"{where}.map: expected 'before' or 'after'")


def parse_features(document: object) -> FeatureSpec:
    """Validate a decoded features JSON; raise ``FeatureSpecError`` naming the bad field."""
    root = _mapping(document, "features")
    fit = _mapping(root.get("fit"), "fit")
    params = FitParams(
        laser_stride=_integer(fit.get("laser_stride"), "fit.laser_stride"),
        ransac_threshold_m=_number(
            fit.get("ransac_threshold_m"), "fit.ransac_threshold_m"
        ),
        ransac_iterations=_integer(
            fit.get("ransac_iterations"), "fit.ransac_iterations"
        ),
        ransac_max_points=_integer(
            fit.get("ransac_max_points"), "fit.ransac_max_points"
        ),
        refit_rounds=_integer(fit.get("refit_rounds"), "fit.refit_rounds"),
        seed=_integer(fit.get("seed"), "fit.seed"),
        min_inliers=_integer(fit.get("min_inliers"), "fit.min_inliers"),
        min_inlier_fraction=_number(
            fit.get("min_inlier_fraction"), "fit.min_inlier_fraction"
        ),
        max_normal_angle_to_laser_deg=_number(
            fit.get("max_normal_angle_to_laser_deg"),
            "fit.max_normal_angle_to_laser_deg",
        ),
        max_pair_angle_deg=_number(
            fit.get("max_pair_angle_deg"), "fit.max_pair_angle_deg"
        ),
        max_corner_condition=_number(
            fit.get("max_corner_condition"), "fit.max_corner_condition"
        ),
    )
    if (
        params.laser_stride < 1
        or params.ransac_iterations < 1
        or params.ransac_max_points < 3
    ):
        raise FeatureSpecError(
            "fit: stride, iterations and max points must be positive"
        )
    planes: dict[str, Box] = {}
    for name, raw in _mapping(root.get("planes"), "planes").items():
        corners = _sequence(
            _mapping(raw, f"planes.{name}").get("box"), f"planes.{name}.box"
        )
        if len(corners) != 2:
            raise FeatureSpecError(f"planes.{name}.box: expected [min xyz, max xyz]")
        low, high = (
            _vec3(corners[0], f"planes.{name}.box[0]"),
            _vec3(corners[1], f"planes.{name}.box[1]"),
        )
        if not all(lo < hi for lo, hi in zip(low, high, strict=True)):
            raise FeatureSpecError(
                f"planes.{name}.box: min must be below max on every axis"
            )
        planes[name] = Box(low, high)
    corner_specs: dict[str, tuple[str, str, str]] = {}
    for name, raw in _mapping(root.get("corners", {}), "corners").items():
        names = _sequence(raw, f"corners.{name}")
        if len(names) != 3 or not all(
            isinstance(n, str) and n in planes for n in names
        ):
            raise FeatureSpecError(f"corners.{name}: expected three known plane names")
        corner_specs[name] = (str(names[0]), str(names[1]), str(names[2]))
    distances: list[DistanceSpec] = []
    for index, raw in enumerate(_sequence(root.get("distances"), "distances")):
        where = f"distances[{index}]"
        row = _mapping(raw, where)
        identifier, kind, note = row.get("id"), row.get("kind"), row.get("note", "")
        if not isinstance(identifier, str) or not isinstance(note, str):
            raise FeatureSpecError(f"{where}: id and note must be strings")
        a, b = _ref(row.get("a"), f"{where}.a"), _ref(row.get("b"), f"{where}.b")
        if kind == "plane_separation":
            if a.feature not in planes or b.feature not in planes:
                raise FeatureSpecError(
                    f"{where}: plane_separation needs two known planes"
                )
            anchor = _vec3(row.get("anchor_xyz_m"), f"{where}.anchor_xyz_m")
            distances.append(
                DistanceSpec(identifier, "plane_separation", a, b, anchor, note)
            )
        elif kind == "corner_corner":
            if a.feature not in corner_specs or b.feature not in corner_specs:
                raise FeatureSpecError(
                    f"{where}: corner_corner needs two known corners"
                )
            distances.append(
                DistanceSpec(identifier, "corner_corner", a, b, None, note)
            )
        else:
            raise FeatureSpecError(
                f"{where}.kind: expected plane_separation or corner_corner"
            )
    return FeatureSpec(params, planes, corner_specs, distances)


# --- Geometry --------------------------------------------------------------------


def _canonical(
    normal: NDArray[np.float64], offset: float
) -> tuple[NDArray[np.float64], float]:
    unit = normal / np.linalg.norm(normal)
    if unit[int(np.argmax(np.abs(unit)))] < 0:
        return -unit, -offset / float(np.linalg.norm(normal))
    return unit, offset / float(np.linalg.norm(normal))


def _least_squares_plane(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2]
    return _canonical(normal, float(normal @ centre))


def fit_plane(
    points: NDArray[np.float64],
    *,
    threshold_m: float,
    iterations: int,
    max_points: int,
    refit_rounds: int,
    seed: int,
) -> PlaneFit | None:
    """RANSAC plane plus least-squares refits on ``points`` (M, 3), metres.

    Hypotheses are scored on a seeded subsample of at most ``max_points``; the refits
    and the reported RMS / inlier count use all points within ``threshold_m`` of the
    plane. Returns ``None`` when fewer than 3 points or no non-degenerate sample exists.
    Deterministic for a given seed; does not modify ``points``.
    """
    if len(points) < 3:
        return None
    rng = np.random.default_rng(seed)
    work = (
        points
        if len(points) <= max_points
        else points[rng.choice(len(points), max_points, replace=False)]
    )
    best_count, best_normal, best_offset = -1, np.zeros(3), 0.0
    samples = rng.integers(0, len(work), size=(iterations, 3))
    for i, j, k in samples:
        normal = np.cross(work[j] - work[i], work[k] - work[i])
        length = float(np.linalg.norm(normal))
        if length < 1e-12:
            continue
        normal = normal / length
        offset = float(normal @ work[i])
        count = int(np.count_nonzero(np.abs(work @ normal - offset) < threshold_m))
        if count > best_count:
            best_count, best_normal, best_offset = count, normal, offset
    if best_count < 3:
        return None
    normal, offset = best_normal, best_offset
    keep = np.abs(points @ normal - offset) < threshold_m
    for _ in range(max(1, refit_rounds)):
        if np.count_nonzero(keep) < 3:
            return None
        normal, offset = _least_squares_plane(points[keep])
        keep = np.abs(points @ normal - offset) < threshold_m
    inliers = int(np.count_nonzero(keep))
    if inliers < 3:
        return None
    rms = float(np.sqrt(np.mean((points[keep] @ normal - offset) ** 2)))
    return PlaneFit(
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        offset_m=offset,
        rms_m=rms,
        inliers=inliers,
        points_in_box=len(points),
    )


def normal_angle_deg(a: PlaneFit, b: PlaneFit) -> float:
    """Unsigned angle between the two plane normals, 0–90 degrees."""
    cosine = abs(float(np.dot(a.normal, b.normal)))
    return math.degrees(math.acos(min(1.0, cosine)))


def plane_separation_m(a: PlaneFit, b: PlaneFit, anchor_xyz_m: Vec3) -> float:
    """Gap between planes ``a`` and ``b`` along their mean normal, through ``anchor_xyz_m``.

    For parallel planes this is the usual offset difference, independent of the anchor.
    Callers must reject near-orthogonal pairs (see ``max_pair_angle_deg``).
    """
    na, nb = np.array(a.normal), np.array(b.normal)
    db = b.offset_m
    if float(na @ nb) < 0:
        nb, db = -nb, -db
    direction = (na + nb) / np.linalg.norm(na + nb)
    anchor = np.array(anchor_xyz_m)
    ta = (a.offset_m - float(na @ anchor)) / float(na @ direction)
    tb = (db - float(nb @ anchor)) / float(nb @ direction)
    return abs(tb - ta)


def corner_point(planes: Sequence[PlaneFit]) -> tuple[Vec3, float]:
    """Intersection of three planes and the condition number of their normal matrix."""
    normals = np.array([p.normal for p in planes])
    offsets = np.array([p.offset_m for p in planes])
    condition = float(np.linalg.cond(normals))
    if not math.isfinite(condition):
        return (math.nan, math.nan, math.nan), condition
    xyz = np.linalg.solve(normals, offsets)
    return (float(xyz[0]), float(xyz[1]), float(xyz[2])), condition


# --- Cloud input -----------------------------------------------------------------


def in_box(points: NDArray[np.float64], box: Box) -> NDArray[np.bool_]:
    return np.all(
        (points >= np.array(box.low)) & (points <= np.array(box.high)), axis=1
    )


def laser_points_in_boxes(
    path: Path, boxes: Mapping[str, Box], *, stride: int
) -> dict[str, NDArray[np.float64]]:
    """Every ``stride``-th laser point inside each box (copies; the .npy is memory-mapped)."""
    laser: NDArray[np.float32] = np.load(path, mmap_mode="r")
    if laser.ndim != 2 or laser.shape[1] != 3:
        raise ValueError(f"{path}: expected an (N, 3) array, got shape {laser.shape}")
    parts: dict[str, list[NDArray[np.float64]]] = {name: [] for name in boxes}
    chunk = LASER_CHUNK_ROWS - LASER_CHUNK_ROWS % stride
    for start in range(0, len(laser), chunk):
        block = np.asarray(laser[start : start + chunk : stride], dtype=np.float64)
        for name, box in boxes.items():
            parts[name].append(block[in_box(block, box)])
    return {
        name: np.concatenate(chunks) if chunks else np.zeros((0, 3))
        for name, chunks in parts.items()
    }


def read_map_xyz(path: Path) -> NDArray[np.float64]:
    """XYZ (metres) of a binary little-endian PLY such as an ``ordo map`` cloud.ply."""
    sizes = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "uchar": "u1",
        "uint8": "u1",
        "ushort": "<u2",
        "int": "<i4",
        "uint": "<u4",
    }
    with path.open("rb") as stream:
        header: list[str] = []
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f"{path}: PLY header has no end_header")
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            header.append(line)
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path}: expected a binary little-endian PLY")
        vertex = next((h for h in header if h.startswith("element vertex")), None)
        if vertex is None:
            raise ValueError(f"{path}: no vertex element")
        count = int(vertex.split()[2])
        fields: list[tuple[str, str]] = []
        for h in header:
            if h.startswith("property"):
                _, kind, name = h.split()
                if kind not in sizes:
                    raise ValueError(f"{path}: unsupported PLY property type {kind}")
                fields.append((name, sizes[kind]))
        data = np.fromfile(stream, dtype=np.dtype(fields), count=count)
    if len(data) != count:
        raise ValueError(f"{path}: expected {count} vertices, read {len(data)}")
    return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)


# --- Measurement -----------------------------------------------------------------


def _fit(points: NDArray[np.float64], params: FitParams) -> PlaneFit | None:
    return fit_plane(
        points,
        threshold_m=params.ransac_threshold_m,
        iterations=params.ransac_iterations,
        max_points=params.ransac_max_points,
        refit_rounds=params.refit_rounds,
        seed=params.seed,
    )


def _support_problems(
    fit: PlaneFit | None, params: FitParams, laser: PlaneFit | None
) -> list[str]:
    if fit is None:
        return ["no plane could be fitted (fewer than 3 usable points)"]
    problems: list[str] = []
    if fit.inliers < params.min_inliers:
        problems.append(f"{fit.inliers} inliers < {params.min_inliers}")
    if fit.inlier_fraction < params.min_inlier_fraction:
        problems.append(
            f"inlier fraction {fit.inlier_fraction:.2f} < {params.min_inlier_fraction}"
        )
    if (
        laser is not None
        and normal_angle_deg(fit, laser) > params.max_normal_angle_to_laser_deg
    ):
        problems.append(
            f"normal {normal_angle_deg(fit, laser):.1f} deg from laser > {params.max_normal_angle_to_laser_deg}"
        )
    return problems


def _plane_report(
    fit: PlaneFit | None, problems: list[str], laser: PlaneFit | None
) -> dict[str, object]:
    report: dict[str, object] = {
        "status": "poorly_supported" if problems else "ok",
        "problems": problems,
    }
    if fit is not None:
        report.update(
            normal=list(fit.normal),
            offset_m=fit.offset_m,
            rms_mm=fit.rms_m * 1000.0,
            inliers=fit.inliers,
            points_in_box=fit.points_in_box,
            inlier_fraction=fit.inlier_fraction,
        )
        if laser is not None:
            report["normal_angle_to_laser_deg"] = normal_angle_deg(fit, laser)
    return report


def measure_distances(
    spec: FeatureSpec,
    laser_points: Mapping[str, NDArray[np.float64]],
    map_points: Mapping[MapName, Mapping[str, NDArray[np.float64]]],
) -> dict[str, object]:
    """Fit every plane in the laser and each map, then evaluate every frozen distance.

    ``laser_points`` and ``map_points[map]`` hold each plane's in-box points (metres,
    laser frame). A distance is ``blocked`` (with a reason) when a feature it needs is
    poorly supported in the laser or in its map, when a plane pair is more than
    ``max_pair_angle_deg`` from parallel, or when a corner's normal matrix condition
    exceeds ``max_corner_condition``; blocked rows carry no map value.
    """
    params = spec.params
    laser_fits = {name: _fit(laser_points[name], params) for name in spec.planes}
    laser_problems = {
        name: _support_problems(fit, params, None) for name, fit in laser_fits.items()
    }
    used: dict[MapName, set[str]] = {"before": set(), "after": set()}
    for distance in spec.distances:
        for ref in (distance.a, distance.b):
            names = (
                spec.corners[ref.feature]
                if distance.kind == "corner_corner"
                else (ref.feature,)
            )
            used[ref.map].update(names)
    map_fits: dict[MapName, dict[str, PlaneFit | None]] = {"before": {}, "after": {}}
    map_problems: dict[MapName, dict[str, list[str]]] = {"before": {}, "after": {}}
    for map_name, names in used.items():
        for name in sorted(names):
            fit = _fit(map_points[map_name][name], params)
            map_fits[map_name][name] = fit
            map_problems[map_name][name] = _support_problems(
                fit, params, laser_fits[name]
            )

    def blocked_by(planes: Sequence[str], map_name: MapName) -> list[str]:
        reasons = [
            f"laser {n}: {'; '.join(laser_problems[n])}"
            for n in planes
            if laser_problems[n]
        ]
        reasons += [
            f"{map_name} map {n}: {'; '.join(map_problems[map_name][n])}"
            for n in planes
            if map_problems[map_name][n]
        ]
        return reasons

    rows: list[dict[str, object]] = []
    for distance in spec.distances:
        row: dict[str, object] = {
            "id": distance.id,
            "kind": distance.kind,
            "a": {"feature": distance.a.feature, "map": distance.a.map},
            "b": {"feature": distance.b.feature, "map": distance.b.map},
            "cross_map": distance.a.map != distance.b.map,
            "note": distance.note,
        }
        if distance.kind == "plane_separation":
            planes_a, planes_b = (distance.a.feature,), (distance.b.feature,)
        else:
            planes_a, planes_b = (
                spec.corners[distance.a.feature],
                spec.corners[distance.b.feature],
            )
        reasons = blocked_by(planes_a, distance.a.map) + blocked_by(
            planes_b, distance.b.map
        )
        if reasons:
            rows.append(row | {"status": "blocked", "reasons": reasons})
            continue
        values: dict[str, float] = {}
        for source in ("laser", "map"):
            fits_a = laser_fits if source == "laser" else map_fits[distance.a.map]
            fits_b = laser_fits if source == "laser" else map_fits[distance.b.map]
            if (
                distance.kind == "plane_separation"
                and distance.anchor_xyz_m is not None
            ):
                fa, fb = fits_a[distance.a.feature], fits_b[distance.b.feature]
                assert (
                    fa is not None and fb is not None
                )  # guaranteed: no support problems
                angle = normal_angle_deg(fa, fb)
                row[f"{source}_pair_angle_deg"] = angle
                if angle > params.max_pair_angle_deg:
                    reasons.append(
                        f"{source} planes {angle:.1f} deg from parallel > {params.max_pair_angle_deg}"
                    )
                values[source] = plane_separation_m(fa, fb, distance.anchor_xyz_m)
            else:
                ends: list[Vec3] = []
                for ref, fits, names in (
                    (distance.a, fits_a, planes_a),
                    (distance.b, fits_b, planes_b),
                ):
                    trio = [fits[n] for n in names]
                    assert all(
                        f is not None for f in trio
                    )  # guaranteed: no support problems
                    xyz, condition = corner_point([f for f in trio if f is not None])
                    row[f"{source}_{ref.feature}_xyz_m"] = list(xyz)
                    row[f"{source}_{ref.feature}_condition"] = condition
                    if not condition <= params.max_corner_condition:
                        reasons.append(
                            f"{source} corner {ref.feature} condition {condition:.1f} > {params.max_corner_condition}"
                        )
                    ends.append(xyz)
                values[source] = float(np.linalg.norm(np.subtract(ends[0], ends[1])))
        if reasons:
            rows.append(row | {"status": "blocked", "reasons": reasons})
            continue
        error = values["map"] - values["laser"]
        rows.append(
            row
            | {
                "status": "ok",
                "laser_m": values["laser"],
                "map_m": values["map"],
                "signed_error_cm": error * 100.0,
                "relative_error_pct": error / values["laser"] * 100.0,
            }
        )
    return {
        "method": "laser_scan",
        "registration": "none (publisher pose chain)",
        "fit_params": asdict(params),
        "planes": {
            "laser": {
                n: _plane_report(laser_fits[n], laser_problems[n], None)
                for n in spec.planes
            },
            "before": {
                n: _plane_report(f, map_problems["before"][n], laser_fits[n])
                for n, f in map_fits["before"].items()
            },
            "after": {
                n: _plane_report(f, map_problems["after"][n], laser_fits[n])
                for n, f in map_fits["after"].items()
            },
        },
        "distances": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--laser-xyz", type=Path, required=True)
    parser.add_argument("--before-map", type=Path, required=True)
    parser.add_argument("--after-map", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    features_path: Path = args.features
    laser_path: Path = args.laser_xyz
    before_path: Path = args.before_map
    after_path: Path = args.after_map
    output_path: Path = args.output
    started = time.monotonic()
    try:
        spec = parse_features(json.loads(features_path.read_text(encoding="utf-8")))
    except (FeatureSpecError, json.JSONDecodeError) as error:
        print(f"{features_path}: {error}", file=sys.stderr)
        return 2
    laser_points = laser_points_in_boxes(
        laser_path, spec.planes, stride=spec.params.laser_stride
    )
    print(f"laser boxes read in {time.monotonic() - started:.0f} s", flush=True)
    map_points: dict[MapName, dict[str, NDArray[np.float64]]] = {}
    sources: tuple[tuple[MapName, Path], ...] = (
        ("before", before_path),
        ("after", after_path),
    )
    for map_name, path in sources:
        cloud = read_map_xyz(path)
        map_points[map_name] = {
            name: cloud[in_box(cloud, box)] for name, box in spec.planes.items()
        }
    result = measure_distances(spec, laser_points, map_points)
    result["inputs"] = {
        "laser_xyz": str(laser_path),
        "before_map": str(before_path),
        "after_map": str(after_path),
        "features": str(features_path),
    }
    result["runtime_s"] = time.monotonic() - started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = result["distances"]
    assert isinstance(rows, list)
    for row in rows:  # pyright: ignore[reportUnknownVariableType]
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
