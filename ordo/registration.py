"""Rigid registration of one walk's cloud onto another's, with held-out validation.

Each walk's world is assumed gravity-aligned (ARKit and ARCore both are), but
the up axis is not hard-coded: ``estimate_up`` fits it from the cloud's
surface normals and the camera trajectory. Both clouds are levelled to +Y up,
the coarse stage searches yaw about +Y plus translation, and point-to-plane
ICP then refines all six degrees of freedom. The returned transform maps source
(walk 2) world coordinates into target (walk 1) world coordinates:
``p_target = R @ p_source + t``. No scale is estimated.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

type Points = NDArray[np.float64]
type Transform = NDArray[np.float64]

# Working resolution: fine enough for ICP to resolve centimetres on indoor
# surfaces, coarse enough to keep a whole-room cloud in tens of thousands.
_ICP_VOXEL_M = 0.05
# Top-down grid for the coarse yaw/translation search.
_GRID_M = 0.10
_YAW_STEP_DEG = 2.0
_COARSE_CANDIDATES = 4
# ICP correspondence gates, coarse to fine.
_ICP_SCHEDULE_M = (0.40, 0.20, 0.10, 0.05)
_ICP_MAX_POINTS = 15000
_FITNESS_GATE_M = 0.05
_HELD_OUT_GATE_M = 0.10
_TILE_M = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class HeldOutFold:
    """One spatial fold: fit on one checkerboard parity, score on the other."""

    fit_parity: int
    held_out_points: int
    median_cm: float
    rms_cm: float
    p90_cm: float
    transform_disagreement_cm: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Registration:
    """Source-to-target rigid transform and its quality evidence.

    ``source_to_target`` is a read-only 4x4. Fitness is the fraction of
    downsampled source points within 5 cm of the target after alignment;
    inlier RMSE is their point-to-point RMS distance. ``uncertainty_cm`` is
    max held-out point-to-plane RMS plus max fold-to-full transform
    disagreement over the overlap box: conservative, not a calibrated sigma.
    """

    source_to_target: Transform
    yaw_deg: float
    fitness: float
    inlier_rmse_cm: float
    point_to_plane_rmse_cm: float
    coarse_yaw_deg: float
    coarse_score: float
    folds: tuple[HeldOutFold, ...]
    uncertainty_cm: float
    # Common-frame mode only: how far (max over the overlap box) the ICP
    # refinement wanted to move walk 2. It is reported, never applied.
    rejected_icp_update_cm: float | None = None


def estimate_up(points_m: Points, camera_positions_m: Points) -> NDArray[np.float64]:
    """Fit the world's unit up vector from a gravity-aligned walk.

    Indoor surfaces are mostly floor, ceiling, tabletops and walls, so the
    normal scatter matrix has three dominant axes; gravity is the one along
    which the walked camera path varies least (cameras stay near chest
    height). The axis is refined from normals within 15 degrees of it.

    Sign: ARKit and ARCore both define world +Y as up, so an axis within 30
    degrees of +/-Y takes the sign with positive Y. Otherwise (an export in
    some other convention) it points from the bulk of the cloud toward the
    cameras; that fallback is wrong when ceilings dominate the cloud, as in
    the public Stray Scanner sample. If the two walks get opposite signs, the
    yaw search cannot align them and the registration gate fails visibly.
    """
    cloud = voxel_downsample(points_m, voxel_m=_ICP_VOXEL_M)
    if len(cloud) < 100 or len(camera_positions_m) < 2:
        raise ValueError("up estimation needs >= 100 cloud voxels and >= 2 cameras")
    normals = _normals(cloud, cKDTree(cloud))
    _, axes = np.linalg.eigh(normals.T @ normals)
    path = camera_positions_m - camera_positions_m.mean(axis=0)
    spread = [float(np.var(path @ axes[:, k])) for k in range(3)]
    # Among the two strongest normal axes (floor/ceiling vs. walls), take the
    # one the camera path barely moves along; ties fall to the strongest.
    up = axes[:, 2] if spread[2] <= spread[1] else axes[:, 1]
    near = normals[np.abs(normals @ up) > math.cos(math.radians(15))]
    if len(near) >= 10:
        signed = near * np.sign(near @ up)[:, None]
        up = signed.mean(axis=0)
    up = up / np.linalg.norm(up)
    if abs(up[1]) >= math.cos(math.radians(30)):
        return up if up[1] > 0 else -up
    if np.median(camera_positions_m @ up) < np.median(cloud @ up):
        up = -up
    return up


def _levelling(up: NDArray[np.float64]) -> Transform:
    """Minimal rotation taking ``up`` to +Y."""
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(up, target)
    sine, cosine = float(np.linalg.norm(axis)), float(up @ target)
    transform = np.eye(4)
    if sine < 1e-9:
        if cosine < 0:
            transform[:3, :3] = np.diag([1.0, -1.0, -1.0])
        return transform
    k = axis / sine
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    transform[:3, :3] = np.eye(3) + sine * skew + (1 - cosine) * skew @ skew
    return transform


def register_clouds(
    source_m: Points,
    target_m: Points,
    *,
    source_up: NDArray[np.float64],
    target_up: NDArray[np.float64],
    common_frame: bool = False,
) -> Registration:
    """Register ``source_m`` (N, 3) onto ``target_m`` (M, 3); inputs are not modified.

    ``*_up`` are each walk's unit up vectors in its own frame (see
    ``estimate_up``). ``yaw_deg`` is the heading change about gravity.
    With ``common_frame`` (walks already reconstructed in one frame, e.g. a
    joint SfM) the coarse search is skipped: ICP starts at identity with the
    fine gates only, and the held-out folds refit from identity too, so the
    validation still measures how well the shared frame actually agrees.
    In that mode the transform is kept at identity: ICP runs only as a
    diagnostic and its would-be update is reported as
    ``rejected_icp_update_cm``. Both folds then score identity residuals on
    their parity (nothing is fitted, so all structure is held out) and the
    uncertainty is their max RMS.
    Raises ValueError if either cloud has too few points to register.
    """
    level_source, level_target = _levelling(source_up), _levelling(target_up)
    source = apply(level_source, voxel_downsample(source_m, voxel_m=_ICP_VOXEL_M))
    target = apply(level_target, voxel_downsample(target_m, voxel_m=_ICP_VOXEL_M))
    if len(source) < 100 or len(target) < 100:
        raise ValueError("registration needs at least 100 points per cloud at 5 cm")
    target_tree = cKDTree(target)
    target_normals = _normals(target, target_tree)

    best: tuple[float, float, Transform, float, float] | None = None
    if common_frame:
        # Identity in native frames, expressed in the levelled frames.
        start = level_target @ np.linalg.inv(level_source)
        candidates = [(0.0, math.nan, start)]
        schedule = _ICP_SCHEDULE_M[-2:]
    else:
        candidates = _coarse_candidates(source, target)
        schedule = _ICP_SCHEDULE_M
    for yaw_deg, score, initial in candidates:
        refined = _icp(
            source,
            target,
            target_tree,
            target_normals,
            initial=initial,
            schedule=schedule,
        )
        fitness, _ = _fitness(source, target_tree, refined)
        if best is None or fitness > best[0]:
            best = (fitness, yaw_deg, refined, score, yaw_deg)
    assert best is not None
    fitness, _, transform, coarse_score, coarse_yaw = best
    rejected: float | None = None
    if common_frame:
        start = candidates[0][2]
        rejected = _box_disagreement_cm(source, full=start, other=transform)
        transform = start
        fitness, _ = _fitness(source, target_tree, transform)
    _, rmse = _fitness(source, target_tree, transform)
    plane_rmse = _point_to_plane_rms(
        apply(transform, source), target_tree, target_normals, gate_m=_FITNESS_GATE_M
    )
    folds = (
        tuple(_identity_fold(source, target, transform, parity=k) for k in (0, 1))
        if common_frame
        else tuple(
            _held_out_fold(
                source,
                target,
                full=transform,
                initial=candidates[0][2]
                if common_frame
                else _yaw_translation(coarse_yaw, transform[:3, 3]),
                fit_parity=parity,
                schedule=schedule,
            )
            for parity in (0, 1)
        )
    )
    scored = [fold for fold in folds if fold.held_out_points > 0]
    uncertainty = (
        max(f.rms_cm for f in scored) + max(f.transform_disagreement_cm for f in scored)
        if scored
        else math.inf
    )
    yaw_deg = math.degrees(math.atan2(transform[0, 2], transform[0, 0]))
    # Levelled-frame solution back to native frames: unlevel(target) . T . level(source).
    native = np.linalg.inv(level_target) @ transform @ level_source
    native.setflags(write=False)
    return Registration(
        source_to_target=native,
        yaw_deg=yaw_deg,
        fitness=fitness,
        inlier_rmse_cm=rmse * 100,
        point_to_plane_rmse_cm=plane_rmse * 100,
        coarse_yaw_deg=coarse_yaw,
        coarse_score=coarse_score,
        folds=folds,
        uncertainty_cm=uncertainty,
        rejected_icp_update_cm=rejected,
    )


def nearest(
    tree: cKDTree, points: Points, *, max_distance_m: float
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Nearest neighbour distance (inf when beyond the gate) and index per point."""
    distance, index = tree.query(
        points, distance_upper_bound=max_distance_m, workers=-1
    )
    return np.asarray(distance, dtype=np.float64), np.asarray(index, dtype=np.int64)


def apply(transform: Transform, points: Points) -> Points:
    """Return a new (N, 3) array ``R @ p + t`` for each row of ``points``."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def voxel_downsample(points: Points, *, voxel_m: float) -> Points:
    """Return the centroid of the points in each occupied cubic voxel."""
    if len(points) == 0:
        return np.empty((0, 3))
    keys = np.floor(points / voxel_m).astype(np.int64)
    keys -= keys.min(axis=0)
    size = keys.max(axis=0) + 1
    # One int64 key per voxel; 1-D unique is far faster than unique(axis=0).
    flat = (keys[:, 0] * size[1] + keys[:, 1]) * size[2] + keys[:, 2]
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse.ravel(), points)
    return sums / counts[:, None]


def _yaw_translation(yaw_deg: float, translation: NDArray[np.float64]) -> Transform:
    """Rotation about +Y by ``yaw_deg`` (right-handed) then translation."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    transform = np.eye(4)
    transform[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    transform[:3, 3] = translation
    return transform


def _column_features(
    points: Points, origin: NDArray[np.float64], shape: tuple[int, int]
) -> NDArray[np.float64]:
    """Top-down XZ image weighting each column by its occupied height span.

    Floors contribute one bin per cell while walls and furniture contribute
    many, so the correlation is driven by vertical structure.
    """
    cells = np.floor((points[:, [0, 2]] - origin) / _GRID_M).astype(np.int64)
    height = np.floor(points[:, 1] / _GRID_M).astype(np.int64)
    inside = (
        (cells >= 0).all(axis=1) & (cells[:, 0] < shape[0]) & (cells[:, 1] < shape[1])
    )
    cells, height = cells[inside], height[inside]
    height -= height.min(initial=0)
    span = int(height.max(initial=0)) + 1
    key = np.unique((cells[:, 0] * shape[1] + cells[:, 1]) * span + height)
    column = key // span
    image = np.zeros(shape)
    np.add.at(image, (column // shape[1], column % shape[1]), 1.0)
    return np.sqrt(image)


def _coarse_candidates(
    source: Points, target: Points
) -> list[tuple[float, float, Transform]]:
    """Best yaw/translation hypotheses by top-down correlation, then vertical offset."""
    t_origin = target[:, [0, 2]].min(axis=0)
    t_shape = tuple(
        np.ceil((target[:, [0, 2]].max(axis=0) - t_origin) / _GRID_M).astype(int) + 1
    )
    t_image = _column_features(target, t_origin, (int(t_shape[0]), int(t_shape[1])))
    scored: list[tuple[float, float, NDArray[np.float64]]] = []
    for yaw in np.arange(0.0, 360.0, _YAW_STEP_DEG):
        scored.append(_best_shift(source, float(yaw), t_image, t_origin))
    scored.sort(key=lambda item: -item[1])
    chosen: list[tuple[float, float, NDArray[np.float64]]] = []
    for yaw, score, shift in scored:
        if all(abs((yaw - c[0] + 180) % 360 - 180) > 10 for c in chosen):
            chosen.append((yaw, score, shift))
        if len(chosen) == _COARSE_CANDIDATES:
            break
    candidates: list[tuple[float, float, Transform]] = []
    for yaw, _, _ in chosen:
        # Refine the yaw at a finer step around each hypothesis.
        fine = max(
            (
                _best_shift(source, yaw + d, t_image, t_origin)
                for d in np.arange(-1.5, 1.6, 0.5)
            ),
            key=lambda item: item[1],
        )
        yaw_f, score_f, xz = fine
        transform = _yaw_translation(yaw_f, np.array([xz[0], 0.0, xz[1]]))
        transform[1, 3] = _vertical_offset(apply(transform, source), target)
        candidates.append((yaw_f % 360, score_f, transform))
    return candidates


def _best_shift(
    source: Points,
    yaw_deg: float,
    t_image: NDArray[np.float64],
    t_origin: NDArray[np.float64],
) -> tuple[float, float, NDArray[np.float64]]:
    rotated = apply(_yaw_translation(yaw_deg, np.zeros(3)), source)
    s_origin = rotated[:, [0, 2]].min(axis=0)
    s_shape = (
        np.ceil((rotated[:, [0, 2]].max(axis=0) - s_origin) / _GRID_M).astype(int) + 1
    )
    s_image = _column_features(rotated, s_origin, (int(s_shape[0]), int(s_shape[1])))
    correlation = fftconvolve(t_image, s_image[::-1, ::-1], mode="full")
    peak = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    # Full-mode index k means source cell 0 lands on target cell k - (S - 1).
    offset_cells = np.array(peak) - (np.array(s_image.shape) - 1)
    shift = t_origin + offset_cells * _GRID_M - s_origin
    return yaw_deg, float(correlation[peak]), shift


def _vertical_offset(source: Points, target: Points) -> float:
    step = 0.02
    low = min(source[:, 1].min(), target[:, 1].min()) - 3.0
    bins = np.arange(low, max(source[:, 1].max(), target[:, 1].max()) + 3.0, step)
    s_hist, _ = np.histogram(source[:, 1], bins=bins)
    t_hist, _ = np.histogram(target[:, 1], bins=bins)
    correlation = np.correlate(t_hist.astype(float), s_hist.astype(float), mode="full")
    lag = int(np.argmax(correlation)) - (len(s_hist) - 1)
    return lag * step


def _normals(points: Points, tree: cKDTree) -> Points:
    _, raw = tree.query(points, k=min(12, len(points)), workers=-1)
    neighbours = np.asarray(raw, dtype=np.int64)
    local = points[neighbours] - points[neighbours].mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local)
    _, vectors = np.linalg.eigh(covariance)
    return vectors[:, :, 0]


def _icp(
    source: Points,
    target: Points,
    tree: cKDTree,
    normals: Points,
    *,
    initial: Transform,
    schedule: tuple[float, ...] = _ICP_SCHEDULE_M,
) -> Transform:
    """Point-to-plane ICP with a small-angle linearised update per iteration."""
    transform = initial.copy()
    # A deterministic stride subsample bounds cost; 15k surface samples at
    # 5 cm still constrain all six degrees of freedom in a room.
    source = source[:: max(1, len(source) // _ICP_MAX_POINTS)]
    for gate in schedule:
        for _ in range(30):
            moved = apply(transform, source)
            distance, index = nearest(tree, moved, max_distance_m=gate)
            valid = np.isfinite(distance)
            if valid.sum() < 6:
                break
            p, q, n = moved[valid], target[index[valid]], normals[index[valid]]
            a: NDArray[np.float64] = np.column_stack([np.cross(p, n), n])
            b: NDArray[np.float64] = np.einsum("ij,ij->i", q - p, n)
            update: NDArray[np.float64] = np.linalg.solve(
                # Tiny damping keeps degenerate (e.g. single-plane) overlaps solvable.
                a.T @ a + 1e-9 * np.eye(6),
                a.T @ b,
            )
            step = _small_motion(update)
            transform = step @ transform
            if np.linalg.norm(update[:3]) < 1e-5 and np.linalg.norm(update[3:]) < 1e-5:
                break
    return transform


def _small_motion(update: NDArray[np.float64]) -> Transform:
    """Exact rotation for the axis-angle part of a linearised ICP update."""
    omega, translation = update[:3], update[3:]
    angle = float(np.linalg.norm(omega))
    rotation = np.eye(3)
    if angle > 0:
        k = omega / angle
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rotation = (
            np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew
        )
    step = np.eye(4)
    step[:3, :3] = rotation
    step[:3, 3] = translation
    return step


def _fitness(
    source: Points, tree: cKDTree, transform: Transform
) -> tuple[float, float]:
    distance, _ = nearest(
        tree, apply(transform, source), max_distance_m=_FITNESS_GATE_M
    )
    inliers = distance[np.isfinite(distance)]
    if len(inliers) == 0:
        return 0.0, math.inf
    return len(inliers) / len(source), float(np.sqrt(np.mean(inliers**2)))


def _point_to_plane_rms(
    moved: Points, tree: cKDTree, normals: Points, *, gate_m: float
) -> float:
    residual = _point_to_plane(moved, tree, normals, gate_m=gate_m)
    return float(np.sqrt(np.mean(residual**2))) if len(residual) else math.inf


def _point_to_plane(
    moved: Points, tree: cKDTree, normals: Points, *, gate_m: float
) -> NDArray[np.float64]:
    distance, index = nearest(tree, moved, max_distance_m=gate_m)
    valid = np.isfinite(distance)
    target = np.asarray(tree.data, dtype=np.float64)[index[valid]]
    return np.abs(np.einsum("ij,ij->i", moved[valid] - target, normals[index[valid]]))


def _box_disagreement_cm(source: Points, *, full: Transform, other: Transform) -> float:
    """Max displacement between two source-to-target maps over the overlap box."""
    aligned = apply(full, source)
    low, high = aligned.min(axis=0), aligned.max(axis=0)
    corners = np.array(
        [
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    )
    corners_source = apply(np.linalg.inv(full), corners)
    return (
        float(np.linalg.norm(apply(other, corners_source) - corners, axis=1).max())
        * 100
    )


def _identity_fold(
    source: Points, target: Points, transform: Transform, *, parity: int
) -> HeldOutFold:
    """Point-to-plane residuals of an unfitted transform on one tile parity."""
    moved = apply(transform, source)
    held_source = moved[_parity(moved) == parity]
    held_target = target[_parity(target) == parity]
    if min(len(held_source), len(held_target)) < 50:
        return HeldOutFold(
            fit_parity=parity,
            held_out_points=0,
            median_cm=math.inf,
            rms_cm=math.inf,
            p90_cm=math.inf,
            transform_disagreement_cm=math.inf,
        )
    tree = cKDTree(held_target)
    residual = _point_to_plane(
        held_source, tree, _normals(held_target, tree), gate_m=_HELD_OUT_GATE_M
    )
    if len(residual) == 0:
        return HeldOutFold(
            fit_parity=parity,
            held_out_points=0,
            median_cm=math.inf,
            rms_cm=math.inf,
            p90_cm=math.inf,
            transform_disagreement_cm=math.inf,
        )
    return HeldOutFold(
        fit_parity=parity,
        held_out_points=len(residual),
        median_cm=float(np.median(residual)) * 100,
        rms_cm=float(np.sqrt(np.mean(residual**2))) * 100,
        p90_cm=float(np.percentile(residual, 90)) * 100,
        transform_disagreement_cm=0.0,
    )


def _parity(points: Points) -> NDArray[np.int64]:
    tiles = np.floor(points[:, [0, 2]] / _TILE_M).astype(np.int64)
    return (tiles.sum(axis=1) % 2).astype(np.int64)


def _held_out_fold(
    source: Points,
    target: Points,
    *,
    full: Transform,
    initial: Transform,
    fit_parity: int,
    schedule: tuple[float, ...],
) -> HeldOutFold:
    """Refit on one checkerboard parity of both clouds; score the other parity.

    Tiles are assigned in the target frame (source after the full alignment),
    so fit and held-out structure are spatially disjoint in both walks. The
    refit starts from the coarse estimate, not from the full ICP result.
    """
    source_parity = _parity(apply(full, source))
    target_parity = _parity(target)
    fit_source = source[source_parity == fit_parity]
    fit_target = target[target_parity == fit_parity]
    held_source = source[source_parity != fit_parity]
    held_target = target[target_parity != fit_parity]
    empty = HeldOutFold(
        fit_parity=fit_parity,
        held_out_points=0,
        median_cm=math.inf,
        rms_cm=math.inf,
        p90_cm=math.inf,
        transform_disagreement_cm=math.inf,
    )
    if min(len(fit_source), len(fit_target), len(held_source), len(held_target)) < 50:
        return empty
    fit_tree = cKDTree(fit_target)
    fold = _icp(
        fit_source,
        fit_target,
        fit_tree,
        _normals(fit_target, fit_tree),
        initial=initial,
        schedule=schedule,
    )
    held_tree = cKDTree(held_target)
    residual = _point_to_plane(
        apply(fold, held_source),
        held_tree,
        _normals(held_target, held_tree),
        gate_m=_HELD_OUT_GATE_M,
    )
    if len(residual) == 0:
        return empty
    aligned = apply(full, source)
    low, high = aligned.min(axis=0), aligned.max(axis=0)
    corners = np.array(
        [
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    )
    # Same physical corner expressed in source coordinates, mapped by both fits.
    corners_source = apply(np.linalg.inv(full), corners)
    disagreement = np.linalg.norm(apply(fold, corners_source) - corners, axis=1).max()
    return HeldOutFold(
        fit_parity=fit_parity,
        held_out_points=len(residual),
        median_cm=float(np.median(residual)) * 100,
        rms_cm=float(np.sqrt(np.mean(residual**2))) * 100,
        p90_cm=float(np.percentile(residual, 90)) * 100,
        transform_disagreement_cm=float(disagreement) * 100,
    )
