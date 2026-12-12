#!/usr/bin/env python3
"""ESTIMATE the metric scale of Ordo's SfM map from independent priors.

Nothing here is a measurement of scale. Each prior pairs one quantity
measured in the map (SfM units) with an assumed real-world range for it
(metres), and implies metres per SfM unit with an interval. The priors are
combined by inverse-variance weighting in log scale, with a chi-square
consistency check and leave-one-out pulls to flag outliers.

Conventions (inputs from `ordo sfm`): every length is in SfM units of the
floor-aligned output frame, +Z up, floor at z = 0. Rotations between the SfM
and output frames are rigid, so lengths are the same in both. Timestamps are
seconds from the walk's first sampled frame.

Uncertainty model: an assumed metric range [low, high] is read as a central
95% interval of a log-normal, so its log-sigma is ln(high/low) / 4. The
measurement's own log-sigma is added in quadrature. The implied scale is
then log-normal with that sigma; intervals reported are 95% (±1.96 sigma).

Run (reads private outputs, writes JSON only):
    uv run --locked python scripts/benchmark/scale_priors.py \
        --run .orchestration/ordo-run --objects-root .orchestration \
        --output .orchestration/score-gaps/scale
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import chi2 as chi2_dist

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ordo.walk_source import read_ply_xyz  # noqa: E402

WALKS: tuple[str, ...] = ("mono", "stereo_gs", "stereo_rs")
STEREO_WALKS: tuple[str, ...] = ("stereo_gs", "stereo_rs")
Z95 = 1.959963984540054

PriorKind = Literal[
    "camera_height",
    "stereo_baseline",
    "shelf_height",
    "aisle_width",
    "walking_speed",
    "basket_length",
    "fridge_height",
]


@dataclass(frozen=True, slots=True)
class MetricRange:
    """Assumed real-world value: [low_m, high_m] is a central 95% interval."""

    low_m: float
    high_m: float
    unit: str
    basis: str

    def __post_init__(self) -> None:
        if not (0.0 < self.low_m < self.high_m and math.isfinite(self.high_m)):
            raise ValueError(f"metric range needs 0 < low < high: {self}")

    @property
    def log_centre(self) -> float:
        return 0.5 * (math.log(self.low_m) + math.log(self.high_m))

    @property
    def log_sigma(self) -> float:
        return math.log(self.high_m / self.low_m) / (2.0 * Z95)


@dataclass(frozen=True, slots=True)
class Measurement:
    """One quantity measured in the map, in SfM units (or SfM units/s).

    `log_sigma` is the measurement's own relative uncertainty (not the prior's).
    """

    value_sfm: float
    log_sigma: float
    count: int
    method: str

    def __post_init__(self) -> None:
        if not (self.value_sfm > 0.0 and math.isfinite(self.value_sfm)):
            raise ValueError(f"measured value must be finite and positive: {self}")
        if not (self.log_sigma >= 0.0 and math.isfinite(self.log_sigma)):
            raise ValueError(f"measurement log-sigma must be finite, >= 0: {self}")


@dataclass(frozen=True, slots=True)
class PriorEstimate:
    """Metres per SfM unit implied by one prior on one walk (or the joint map)."""

    kind: PriorKind
    walk: str
    measurement: Measurement
    metric: MetricRange
    in_consensus: bool
    note: str

    @property
    def name(self) -> str:
        return f"{self.kind}:{self.walk}"

    @property
    def log_scale(self) -> float:
        return self.metric.log_centre - math.log(self.measurement.value_sfm)

    @property
    def log_sigma(self) -> float:
        return math.hypot(self.metric.log_sigma, self.measurement.log_sigma)


@dataclass(frozen=True, slots=True)
class Combined:
    """Inverse-variance weighted mean of log-scale estimates."""

    log_scale: float
    log_sigma: float
    chi2: float
    dof: int

    @property
    def p_value(self) -> float:
        return float(chi2_dist.sf(self.chi2, self.dof)) if self.dof > 0 else 1.0

    @property
    def birge_ratio(self) -> float:
        return math.sqrt(self.chi2 / self.dof) if self.dof > 0 else 1.0


@dataclass(frozen=True, slots=True)
class Consensus:
    """Consensus with outliers removed and sigma inflated by the Birge ratio if > 1."""

    all_priors: Combined
    kept: Combined
    pulls: tuple[tuple[str, float], ...]
    outliers: tuple[str, ...]

    @property
    def log_sigma(self) -> float:
        return self.kept.log_sigma * max(1.0, self.kept.birge_ratio)


def combine_log_estimates(values: Sequence[float], sigmas: Sequence[float]) -> Combined:
    """Inverse-variance mean of independent log-scale estimates, with chi-square."""
    if len(values) != len(sigmas) or not values:
        raise ValueError("need equal, non-empty value and sigma lists")
    if any(not (s > 0.0 and math.isfinite(s)) for s in sigmas):
        raise ValueError("every sigma must be finite and positive")
    weights = [1.0 / (s * s) for s in sigmas]
    total = sum(weights)
    mean = sum(w * v for w, v in zip(weights, values, strict=True)) / total
    chi2 = sum(w * (v - mean) ** 2 for w, v in zip(weights, values, strict=True))
    return Combined(
        log_scale=mean, log_sigma=math.sqrt(1.0 / total), chi2=chi2, dof=len(values) - 1
    )


def consensus(
    estimates: Sequence[PriorEstimate], *, outlier_z: float = 2.0
) -> Consensus:
    """Combine the estimates marked `in_consensus`.

    Outliers are removed one at a time: while more than two priors remain,
    the prior with the largest |leave-one-out pull| is dropped if that pull
    exceeds `outlier_z`. Pulls reported are from the full set.
    """
    used = [e for e in estimates if e.in_consensus]
    if len(used) < 2:
        raise ValueError("consensus needs at least two priors")
    every = combine_log_estimates(
        [e.log_scale for e in used], [e.log_sigma for e in used]
    )
    pulls = leave_one_out_pulls(used)
    kept_list: list[PriorEstimate] = list(used)
    outliers: list[str] = []
    while len(kept_list) > 2:
        name, pull = max(leave_one_out_pulls(kept_list), key=lambda item: abs(item[1]))
        if abs(pull) <= outlier_z:
            break
        outliers.append(name)
        kept_list = [e for e in kept_list if e.name != name]
    kept = combine_log_estimates(
        [e.log_scale for e in kept_list], [e.log_sigma for e in kept_list]
    )
    return Consensus(all_priors=every, kept=kept, pulls=pulls, outliers=tuple(outliers))


def leave_one_out_pulls(used: Sequence[PriorEstimate]) -> tuple[tuple[str, float], ...]:
    """(name, pull) where pull = (x_i - mean of the others) / combined sigma."""
    pulls: list[tuple[str, float]] = []
    for i, est in enumerate(used):
        rest = [*used[:i], *used[i + 1 :]]
        other = combine_log_estimates(
            [e.log_scale for e in rest], [e.log_sigma for e in rest]
        )
        pull = (est.log_scale - other.log_scale) / math.hypot(
            est.log_sigma, other.log_sigma
        )
        pulls.append((est.name, pull))
    return tuple(pulls)


def pool_walks(
    estimates: Sequence[PriorEstimate], *, walk: str = "joint"
) -> PriorEstimate:
    """One estimate of a prior kind for the joint map from its per-walk estimates.

    The assumed metric range is shared by every walk, so its sigma is NOT
    reduced by pooling; only the measurement part is. The pooled measurement
    sigma is the larger of the inverse-variance standard error and the
    standard error of the walk-to-walk scatter.
    """
    if not estimates:
        raise ValueError("nothing to pool")
    kinds = {e.kind for e in estimates}
    if len(kinds) != 1:
        raise ValueError(f"pool one prior kind at a time, got {sorted(kinds)}")
    logs = [math.log(e.measurement.value_sfm) for e in estimates]
    sig = [max(e.measurement.log_sigma, 1e-6) for e in estimates]
    combined = combine_log_estimates(logs, sig)
    scatter = (
        float(np.std(logs, ddof=1)) / math.sqrt(len(logs)) if len(logs) > 1 else 0.0
    )
    first = estimates[0]
    return PriorEstimate(
        kind=first.kind,
        walk=walk,
        measurement=Measurement(
            value_sfm=math.exp(combined.log_scale),
            log_sigma=max(combined.log_sigma, scatter),
            count=sum(e.measurement.count for e in estimates),
            method=f"pooled over {', '.join(e.walk for e in estimates)}",
        ),
        metric=first.metric,
        in_consensus=all(e.in_consensus for e in estimates),
        note=first.note,
    )


# --- scale-free measurements in the map -------------------------------------------


def robust_log_sem(values: NDArray[np.float64], *, effective_n: float) -> float:
    """Standard error of the median of log(values): 1.2533 * 1.4826 * MAD / sqrt(n)."""
    logs = np.log(values)
    mad = float(np.median(np.abs(logs - np.median(logs))))
    return 1.2533 * 1.4826 * mad / math.sqrt(max(effective_n, 1.0))


def camera_height(
    positions: NDArray[np.float64],
    *,
    floor_offset_sfm: float,
    frames_per_independent: int = 10,
) -> Measurement:
    """Median camera z above the floor plane z = 0.

    `floor_offset_sfm` is the difference between the local floor seen under
    the cameras and the global plane; it enters as a systematic sigma.
    """
    z = positions[:, 2]
    if len(z) == 0 or np.any(z <= 0.0):
        raise ValueError("camera heights must be positive (cameras above the floor)")
    median = float(np.median(z))
    sem = robust_log_sem(z, effective_n=len(z) / frames_per_independent)
    floor = abs(floor_offset_sfm) / median
    return Measurement(
        value_sfm=median,
        log_sigma=math.hypot(sem, floor),
        count=len(z),
        method="median camera z above the fitted floor (z = 0)",
    )


def local_floor_offset(
    cloud: NDArray[np.float64], positions: NDArray[np.float64], *, stride: int = 5
) -> float:
    """Median of the densest z (1% of camera height bins) under the cameras,
    within 0.4 camera heights horizontally and ±0.3 camera heights of z = 0.

    Scale-free: every distance is a fraction of the median camera height.
    Returns 0.0 if no camera has enough cloud below it.
    """
    h = float(np.median(positions[:, 2]))
    tree = cKDTree(cloud[:, :2])
    modes: list[float] = []
    for cam in positions[::stride]:
        idx = tree.query_ball_point(cam[:2], 0.4 * h)
        z = cloud[np.asarray(idx, dtype=np.int64), 2]
        z = z[(z < 0.3 * h) & (z > -0.3 * h)]
        if len(z) < 50:
            continue
        hist, edges = np.histogram(z, bins=np.arange(-0.3 * h, 0.3 * h, 0.01 * h))
        k = int(np.argmax(hist))
        modes.append(0.5 * float(edges[k] + edges[k + 1]))
    return float(np.median(modes)) if modes else 0.0


def walking_speed(
    positions: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    *,
    window_s: float = 1.0,
    seconds_per_independent: float = 5.0,
) -> Measurement:
    """Median horizontal camera speed over sliding windows of about `window_s`."""
    if len(positions) != len(timestamps_s) or len(positions) < 3:
        raise ValueError("need matching positions and timestamps, at least 3")
    dt = float(np.median(np.diff(timestamps_s)))
    if dt <= 0.0:
        raise ValueError("timestamps must increase")
    k = max(1, round(window_s / dt))
    dist = np.linalg.norm(positions[k:, :2] - positions[:-k, :2], axis=1)
    speed = dist / (timestamps_s[k:] - timestamps_s[:-k])
    speed = speed[speed > 0.0]
    duration = float(timestamps_s[-1] - timestamps_s[0])
    return Measurement(
        value_sfm=float(np.median(speed)),
        log_sigma=robust_log_sem(speed, effective_n=duration / seconds_per_independent),
        count=len(speed),
        method=f"median horizontal speed over {k}-sample (~{k * dt:.2f} s) windows",
    )


@dataclass(frozen=True, slots=True)
class Footprint:
    """Axis-aligned box of a detected object, output frame, SfM units."""

    object_id: str
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]


def top_edge(
    z: NDArray[np.float64], *, bins: int = 50, drop_fraction: float = 0.25
) -> float:
    """Upper edge of the main vertical extent of points (scale-free).

    Bins z from its 1st to 99th percentile into `bins` bins, takes the median
    count of the bins between the 5th and 95th percentile as the body
    density, and walks up from the median z until two consecutive bins fall
    below `drop_fraction` of it. Unlike a high percentile, this is unbiased
    for a uniformly filled shelf face and ignores sparse ceiling points.
    """
    q = np.percentile(z, [1, 5, 50, 95, 99]).astype(np.float64)
    low, p5, mid, p95, high = (float(q[i]) for i in range(5))
    counts, edges = np.histogram(z, bins=bins, range=(low, high))
    centres = 0.5 * (edges[:-1] + edges[1:])
    body = counts[(centres >= p5) & (centres <= p95)]
    density = float(np.median(body)) if len(body) else float(np.median(counts))
    start = int(np.searchsorted(edges, mid)) - 1
    for k in range(max(start, 0), bins - 1):
        if (
            counts[k] < drop_fraction * density
            and counts[k + 1] < drop_fraction * density
        ):
            return float(edges[k])
    return float(edges[-1])


def shelf_tops(
    cloud: NDArray[np.float64],
    shelves: Sequence[Footprint],
    *,
    min_points: int = 500,
) -> NDArray[np.float64]:
    """Top edge (see `top_edge`) of the cloud inside each shelf's xy footprint.

    Shelves with fewer than `min_points` points are skipped.
    """
    tops: list[float] = []
    for shelf in shelves:
        lo = np.asarray(shelf.min_xyz[:2])
        hi = np.asarray(shelf.max_xyz[:2])
        inside = np.all((cloud[:, :2] >= lo) & (cloud[:, :2] <= hi), axis=1)
        z = cloud[inside, 2]
        if len(z) >= min_points:
            tops.append(top_edge(z))
    return np.asarray(tops, dtype=np.float64)


def shelf_height(
    cloud: NDArray[np.float64], shelves: Sequence[Footprint], *, floor_offset_sfm: float
) -> Measurement:
    tops = shelf_tops(cloud, shelves)
    if len(tops) < 3:
        raise ValueError(f"only {len(tops)} shelf sections had enough cloud points")
    tops = tops[tops > 0.0]
    median = float(np.median(tops))
    return Measurement(
        value_sfm=median,
        log_sigma=math.hypot(
            robust_log_sem(tops, effective_n=len(tops)), abs(floor_offset_sfm) / median
        ),
        count=len(tops),
        method="median over shelf sections of the top edge of cloud z in the footprint",
    )


def aisle_widths(
    cloud: NDArray[np.float64],
    positions: NDArray[np.float64],
    *,
    stride: int = 2,
    min_side_points: int = 30,
) -> NDArray[np.float64]:
    """Free width across the walking direction at each sampled camera position.

    Scale-free slice: points 0.3–0.9 camera heights above the floor, within
    ±0.15 camera heights along the heading and 3 camera heights across it.
    Each side's distance is the 5th percentile of the lateral distances on
    that side; the width is their sum. Frames with fewer than
    `min_side_points` on either side, or nearly stationary, are skipped.
    """
    h = float(np.median(positions[:, 2]))
    band = cloud[(cloud[:, 2] > 0.3 * h) & (cloud[:, 2] < 0.9 * h), :2]
    tree = cKDTree(band)
    widths: list[float] = []
    for i in range(3, len(positions) - 3, stride):
        heading = positions[i + 3, :2] - positions[i - 3, :2]
        norm = float(np.linalg.norm(heading))
        if norm < 0.07 * h:
            continue
        t = heading / norm
        n = np.array([-t[1], t[0]])
        idx = tree.query_ball_point(positions[i, :2], 3.0 * h)
        rel = band[np.asarray(idx, dtype=np.int64)] - positions[i, :2]
        slab = np.abs(rel @ t) < 0.15 * h
        lateral = rel[slab] @ n
        left = lateral[lateral > 0.0]
        right = -lateral[lateral < 0.0]
        if len(left) < min_side_points or len(right) < min_side_points:
            continue
        widths.append(float(np.percentile(left, 5) + np.percentile(right, 5)))
    return np.asarray(widths, dtype=np.float64)


def aisle_width(
    cloud: NDArray[np.float64],
    positions: NDArray[np.float64],
    *,
    frames_per_independent: int = 5,
) -> Measurement:
    widths = aisle_widths(cloud, positions)
    widths = widths[widths > 0.0]
    if len(widths) < 10:
        raise ValueError(f"only {len(widths)} frames gave an aisle width")
    return Measurement(
        value_sfm=float(np.median(widths)),
        log_sigma=robust_log_sem(
            widths, effective_n=len(widths) / frames_per_independent
        ),
        count=len(widths),
        method="median over walking frames of the free width across the heading (cloud slice)",
    )


@dataclass(frozen=True, slots=True)
class UnconstrainedBaseline:
    """Per-frame L-R baseline before the rig constraint (from report.json)."""

    median_sfm: float
    relative_mad: float
    frames: int


def rig_baseline(
    left_centres: NDArray[np.float64],
    right_centres: NDArray[np.float64],
    *,
    unconstrained: UnconstrainedBaseline,
    frames_per_independent: int = 10,
) -> Measurement:
    """Median left-right camera centre distance of the rig-constrained model.

    The rig makes every frame's distance equal, so the spread there says
    nothing. The measurement sigma is instead the rig-vs-unconstrained
    difference plus the unconstrained per-frame scatter's standard error.
    """
    if left_centres.shape != right_centres.shape or len(left_centres) == 0:
        raise ValueError("need matching, non-empty left and right centre arrays")
    d = np.linalg.norm(left_centres - right_centres, axis=1)
    median = float(np.median(d))
    shift = abs(math.log(median / unconstrained.median_sfm))
    scatter = unconstrained.relative_mad / math.sqrt(
        max(unconstrained.frames / frames_per_independent, 1.0)
    )
    return Measurement(
        value_sfm=median,
        log_sigma=math.hypot(shift, scatter),
        count=len(d),
        method="median |C_right - C_left| over frames of the rig-constrained model",
    )


# --- assumed metric ranges (assumptions, not measurements) --------------------------

CAMERA_HEIGHT = MetricRange(
    1.2,
    1.7,
    "m",
    "Worn camera height above floor, chest to head mount. Adult stature ~1.55-1.85 m; "
    "sternum ~0.72x stature (1.1-1.35 m), eye level ~0.93x stature (1.45-1.72 m). "
    "Mount position is not documented, so the range spans both.",
)
STEREO_BASELINE = MetricRange(
    0.05,
    0.13,
    "m",
    "Wearable / compact stereo rigs: 5 cm (RealSense D435), 6.3 cm (ZED Mini, human IPD "
    "~6.3 cm), 12 cm (ZED 2). Weak: the rig is unknown and need not be in this range.",
)
SHELF_HEIGHT = MetricRange(
    1.5,
    2.4,
    "m",
    "Supermarket gondola / wall shelving heights: common sizes 1.37-2.13 m (54-84 in) "
    "for gondolas, up to ~2.4 m for wall bays. Top of stocked shelf, not ceiling.",
)
AISLE_WIDTH = MetricRange(
    1.2,
    2.4,
    "m",
    "Grocery aisle clear width between facing shelves: ~1.2-1.5 m secondary aisles, "
    "1.8-2.4 m main aisles; 0.91 m is the accessibility minimum.",
)
WALKING_SPEED = MetricRange(
    1.2,
    1.4,
    "m/s",
    "Typical adult preferred walking speed (~1.2-1.4 m/s, pedestrian literature). "
    "Assumes the wearer walked at normal pace; in-store browsing is often slower.",
)
BASKET_LENGTH = MetricRange(
    0.40,
    0.50,
    "m",
    "Standard hand-held shopping basket, long side ~40-48 cm.",
)
FRIDGE_HEIGHT = MetricRange(
    1.8,
    2.1,
    "m",
    "Upright multideck / glass-door display fridge height. A chest freezer (~0.85 m) "
    "would not fit this range; the fridge type is not verified.",
)


# --- loading the private run outputs -------------------------------------------------


def _object(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a JSON object")
    # Decoded JSON: keys are str, values are re-validated by the caller.
    return {str(k): v for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a JSON array")
    return list(value)  # pyright: ignore[reportUnknownArgumentType]


def _float(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where}: expected a number")
    return float(value)


def _xyz(value: object, where: str) -> tuple[float, float, float]:
    items = _list(value, where)
    if len(items) != 3:
        raise ValueError(f"{where}: expected 3 numbers")
    return (_float(items[0], where), _float(items[1], where), _float(items[2], where))


def load_json(path: Path) -> dict[str, object]:
    return _object(json.loads(path.read_text(encoding="utf-8")), str(path))


@dataclass(frozen=True, slots=True)
class Trajectory:
    positions: NDArray[np.float64]
    timestamps_s: NDArray[np.float64]


def load_trajectory(path: Path) -> Trajectory:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: empty trajectory")
    pos = np.array(
        [[float(r["x_sfm"]), float(r["y_sfm"]), float(r["z_sfm"])] for r in rows]
    )
    t = np.array([float(r["timestamp_s"]) for r in rows])
    return Trajectory(positions=pos, timestamps_s=t)


def load_stereo_centres(
    ledger_path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Left and right camera centres (translation of camera_to_world) per frame."""
    ledger = load_json(ledger_path)
    left: list[tuple[float, float, float]] = []
    right: list[tuple[float, float, float]] = []
    for i, frame_value in enumerate(
        _list(ledger.get("frames"), f"{ledger_path}: frames")
    ):
        views = _object(
            _object(frame_value, f"frame {i}").get("views"), f"frame {i} views"
        )
        if "left" not in views or "right" not in views:
            continue
        centres: list[tuple[float, float, float]] = []
        for side in ("left", "right"):
            pose = _object(
                _object(views[side], f"frame {i} {side}").get("pose"), "pose"
            )
            rows = _list(
                pose.get("camera_to_world"), f"frame {i} {side} camera_to_world"
            )
            if len(rows) != 4:
                raise ValueError(
                    f"{ledger_path}: frame {i} {side}: expected a 4x4 matrix"
                )
            col = [_float(_list(rows[r], "row")[3], "translation") for r in range(3)]
            centres.append((col[0], col[1], col[2]))
        left.append(centres[0])
        right.append(centres[1])
    return np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)


def load_footprints(inventory_path: Path, label: str) -> list[Footprint]:
    inv = load_json(inventory_path)
    result: list[Footprint] = []
    for i, value in enumerate(_list(inv.get("objects"), f"{inventory_path}: objects")):
        obj = _object(value, f"{inventory_path}: object {i}")
        if obj.get("label") != label:
            continue
        box = _object(obj.get("aabb_m"), f"object {i} aabb_m")
        result.append(
            Footprint(
                object_id=str(obj.get("id")),
                min_xyz=_xyz(box.get("min_m"), f"object {i} min_m"),
                max_xyz=_xyz(box.get("max_m"), f"object {i} max_m"),
            )
        )
    return result


def report_baseline_sfm(report_path: Path) -> tuple[float, UnconstrainedBaseline]:
    """(rig-constrained baseline, unconstrained per-frame statistics) from report.json."""
    report = load_json(report_path)
    rig = _object(report.get("stereo_extrinsics"), f"{report_path}: stereo_extrinsics")
    free = _object(
        report.get("stereo_extrinsics_unconstrained"), f"{report_path}: unconstrained"
    )
    frames = _object(report.get("frames"), f"{report_path}: frames")
    left = _object(frames.get("left"), f"{report_path}: frames.left")
    return _float(rig.get("baseline_sfm"), "baseline_sfm"), UnconstrainedBaseline(
        median_sfm=_float(free.get("baseline_sfm"), "baseline_sfm"),
        relative_mad=_float(free.get("baseline_relative_mad"), "baseline_relative_mad"),
        frames=int(_float(left.get("registered"), "registered")),
    )


# --- assembling the estimates --------------------------------------------------------


def box_estimate(
    kind: PriorKind,
    walk: str,
    boxes: Sequence[Footprint],
    metric: MetricRange,
    *,
    vertical: bool,
) -> PriorEstimate | None:
    """Diagnostic only: detector boxes are 5-95% percentiles of back-projected
    mask points, which are loose, so these never enter the consensus."""
    sizes: list[float] = []
    for box in boxes:
        ext = np.asarray(box.max_xyz) - np.asarray(box.min_xyz)
        size = float(box.max_xyz[2]) if vertical else float(max(ext[0], ext[1]))
        if size > 0.0:
            sizes.append(size)
    if not sizes:
        return None
    arr = np.asarray(sizes, dtype=np.float64)
    return PriorEstimate(
        kind=kind,
        walk=walk,
        measurement=Measurement(
            value_sfm=float(np.median(arr)),
            log_sigma=max(0.25, robust_log_sem(arr, effective_n=len(arr))),
            count=len(arr),
            method=(
                "median detector box top z"
                if vertical
                else "median detector box long side"
            ),
        ),
        metric=metric,
        in_consensus=False,
        note="diagnostic: loose detector boxes (inventory aabb), excluded from consensus",
    )


def walk_estimates(
    run: Path, objects_root: Path, walk: str, *, floor_cloud: NDArray[np.float64]
) -> list[PriorEstimate]:
    """Every prior for one walk. `floor_cloud` (the joint dense cloud, same
    frame) is used only for the local floor check under the cameras, because
    the mono sparse and RS dense clouds see too little floor."""
    traj = load_trajectory(run / walk / "trajectory.csv")
    cloud = read_ply_xyz(run / walk / "cloud.ply")
    inventory = objects_root / f"objects-{walk}" / "inventory.json"
    offset = local_floor_offset(floor_cloud, traj.positions)
    out: list[PriorEstimate] = [
        PriorEstimate(
            "camera_height",
            walk,
            camera_height(traj.positions, floor_offset_sfm=offset),
            CAMERA_HEIGHT,
            True,
            f"local floor under cameras (joint cloud) is {offset:+.3f} SfM units from z = 0",
        ),
        PriorEstimate(
            "walking_speed",
            walk,
            walking_speed(traj.positions, traj.timestamps_s),
            WALKING_SPEED,
            True,
            "timestamps from sampled-frame PTS (30 fps video, 3 Hz samples)",
        ),
        PriorEstimate(
            "shelf_height",
            walk,
            shelf_height(
                cloud,
                load_footprints(inventory, "shelf section"),
                floor_offset_sfm=offset,
            ),
            SHELF_HEIGHT,
            True,
            "walk's own cloud inside detected shelf-section footprints",
        ),
        PriorEstimate(
            "aisle_width",
            walk,
            aisle_width(cloud, traj.positions),
            AISLE_WIDTH,
            True,
            "walk's own cloud, horizontal slice 0.3-0.9 camera heights",
        ),
    ]
    if walk in STEREO_WALKS:
        left, right = load_stereo_centres(run / walk / "ledger.json")
        _, unconstrained = report_baseline_sfm(run / walk / "report.json")
        out.append(
            PriorEstimate(
                "stereo_baseline",
                walk,
                rig_baseline(left, right, unconstrained=unconstrained),
                STEREO_BASELINE,
                True,
                "rig-constrained left/right poses in ledger.json; each rig is its own "
                "device, so rigs are not pooled",
            )
        )
    diagnostics: tuple[tuple[PriorKind, str, MetricRange, bool], ...] = (
        ("basket_length", "shopping basket", BASKET_LENGTH, False),
        ("fridge_height", "fridge/freezer", FRIDGE_HEIGHT, True),
    )
    for kind, label, metric, vertical in diagnostics:
        est = box_estimate(
            kind, walk, load_footprints(inventory, label), metric, vertical=vertical
        )
        if est is not None:
            out.append(est)
    return out


def interval(log_scale: float, log_sigma: float) -> tuple[float, float]:
    return math.exp(log_scale - Z95 * log_sigma), math.exp(log_scale + Z95 * log_sigma)


def estimate_json(est: PriorEstimate) -> dict[str, object]:
    low, high = interval(est.log_scale, est.log_sigma)
    m = est.measurement
    return {
        "prior": est.kind,
        "walk": est.walk,
        "value_sfm": m.value_sfm,
        "value_unit": "sfm/s" if est.metric.unit == "m/s" else "sfm",
        "measurement_log_sigma": m.log_sigma,
        "measurement_count": m.count,
        "method": m.method,
        "assumed_metric_range_95": [est.metric.low_m, est.metric.high_m],
        "assumed_metric_unit": est.metric.unit,
        "assumption_basis": est.metric.basis,
        "metres_per_unit": math.exp(est.log_scale),
        "metres_per_unit_95": [low, high],
        "log_sigma_total": est.log_sigma,
        "in_consensus": est.in_consensus,
        "note": est.note,
    }


def consensus_json(result: Consensus) -> dict[str, object]:
    sigma = result.log_sigma
    low, high = interval(result.kept.log_scale, sigma)
    a = result.all_priors
    a_low, a_high = interval(a.log_scale, a.log_sigma * max(1.0, a.birge_ratio))
    return {
        "metres_per_unit": math.exp(result.kept.log_scale),
        "metres_per_unit_95": [low, high],
        "log_sigma": sigma,
        "chi2": result.kept.chi2,
        "dof": result.kept.dof,
        "p_value": result.kept.p_value,
        "birge_ratio": result.kept.birge_ratio,
        "outliers_excluded": list(result.outliers),
        "pulls_leave_one_out": {name: pull for name, pull in result.pulls},
        "all_priors_included": {
            "metres_per_unit": math.exp(a.log_scale),
            "metres_per_unit_95": [a_low, a_high],
            "chi2": a.chi2,
            "dof": a.dof,
            "p_value": a.p_value,
            "birge_ratio": a.birge_ratio,
        },
        "verdict": verdict(result),
    }


def verdict(result: Consensus) -> str:
    if result.kept.p_value < 0.05:
        return "inconsistent: kept priors still disagree beyond their errors (p < 0.05)"
    if result.outliers:
        return "consistent after excluding outliers: " + ", ".join(result.outliers)
    return "consistent: every prior agrees with the rest within its error"


def cross_walk_agreement(per_walk: dict[str, list[PriorEstimate]]) -> dict[str, object]:
    """Scale-free check that walks share one frame: same-store quantities
    (shelf height, aisle width) should match across walks; camera height and
    speed may legitimately differ (mount, pace)."""
    out: dict[str, object] = {}
    kinds: tuple[PriorKind, ...] = (
        "shelf_height",
        "aisle_width",
        "camera_height",
        "walking_speed",
    )
    for kind in kinds:
        vals = {
            w: e.measurement
            for w, ests in per_walk.items()
            for e in ests
            if e.kind == kind
        }
        if len(vals) < 2:
            continue
        ref = vals["stereo_gs"] if "stereo_gs" in vals else next(iter(vals.values()))
        out[kind] = {
            w: {
                "value_sfm": m.value_sfm,
                "ratio_to_stereo_gs": m.value_sfm / ref.value_sfm,
                "measurement_log_sigma": m.log_sigma,
            }
            for w, m in vals.items()
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    parser.add_argument(
        "--run", type=Path, required=True, help="ordo sfm output directory"
    )
    parser.add_argument(
        "--objects-root",
        type=Path,
        required=True,
        help="directory with objects-<walk>/",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="JSON output directory"
    )
    args = parser.parse_args(argv)
    run: Path = args.run
    objects_root: Path = args.objects_root
    output: Path = args.output

    joint_cloud = read_ply_xyz(run / "joint" / "cloud.ply")
    per_walk = {
        w: walk_estimates(run, objects_root, w, floor_cloud=joint_cloud) for w in WALKS
    }
    del joint_cloud
    rig_sfm, free = report_baseline_sfm(run / "stereo_gs" / "report.json")
    rs_rig_sfm, rs_free = report_baseline_sfm(run / "stereo_rs" / "report.json")

    walks_json: dict[str, object] = {}
    for walk, ests in per_walk.items():
        walks_json[walk] = {
            "priors": [estimate_json(e) for e in ests],
            "consensus": consensus_json(consensus(ests)),
        }
    kinds: list[PriorKind] = []
    for ests in per_walk.values():
        for e in ests:
            if e.kind not in kinds:
                kinds.append(e.kind)
    # Same-kind priors share their assumed range, so walks are pooled into one
    # estimate per kind. The two stereo rigs are different devices with
    # different physical baselines, so each rig stays its own estimate.
    pooled: list[PriorEstimate] = []
    for kind in kinds:
        same = [e for ests in per_walk.values() for e in ests if e.kind == kind]
        pooled.extend(same if kind == "stereo_baseline" else [pool_walks(same)])
    joint = consensus(pooled)
    s = math.exp(joint.kept.log_scale)
    low, high = interval(joint.kept.log_scale, joint.log_sigma)
    result: dict[str, object] = {
        "status": "ESTIMATED (not measured): metres per SfM unit from assumed real-world sizes",
        "units": "metres per SfM unit of the ordo sfm output frame (+Z up, floor z = 0)",
        "uncertainty_model": (
            "assumed range = central 95% of a log-normal (sigma = ln(high/low)/3.92); "
            "measurement sigma added in quadrature; intervals are 95%; consensus is the "
            "inverse-variance mean in log scale after excluding priors with |leave-one-out "
            "pull| > 2, sigma inflated by the Birge ratio when chi2/dof > 1"
        ),
        "stereo_baseline_sfm": {
            "stereo_gs": {"rig": rig_sfm, "unconstrained_median": free.median_sfm},
            "stereo_rs": {
                "rig": rs_rig_sfm,
                "unconstrained_median": rs_free.median_sfm,
            },
            "use": (
                "`--baseline-m <metres> --baseline-walk stereo_gs` sets metres_per_unit = "
                "baseline_m / stereo_gs rig baseline_sfm"
            ),
        },
        "walks": walks_json,
        "joint": {
            "priors": [estimate_json(e) for e in pooled],
            "consensus": consensus_json(joint),
            "equivalent_baseline_m": {
                "stereo_gs": [s * rig_sfm, low * rig_sfm, high * rig_sfm],
                "stereo_rs": [s * rs_rig_sfm, low * rs_rig_sfm, high * rs_rig_sfm],
            },
        },
        "cross_walk_agreement_sfm": cross_walk_agreement(per_walk),
        "examples_metres": examples(per_walk, run, s, low, high),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "scale_priors.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"joint consensus {s:.3f} m/unit (95% {low:.3f}-{high:.3f}); wrote {path}")
    return 0


def examples(
    per_walk: dict[str, list[PriorEstimate]],
    run: Path,
    scale: float,
    low: float,
    high: float,
) -> dict[str, object]:
    """A few map quantities converted with the consensus scale (point value and
    the consensus 95% interval; the map's own measurement spread is not added)."""
    out: dict[str, object] = {}
    gs = {e.kind: e.measurement.value_sfm for e in per_walk["stereo_gs"]}
    for name, value in (
        ("aisle_width_stereo_gs", gs["aisle_width"]),
        ("shelf_height_stereo_gs", gs["shelf_height"]),
    ):
        out[name] = {"sfm": value, "metres": [value * scale, value * low, value * high]}
    for walk in WALKS:
        traj = load_trajectory(run / walk / "trajectory.csv")
        steps = np.linalg.norm(np.diff(traj.positions, axis=0), axis=1)
        length = float(np.sum(steps))
        out[f"path_length_{walk}"] = {
            "sfm": length,
            "metres": [length * scale, length * low, length * high],
            "duration_s": float(traj.timestamps_s[-1] - traj.timestamps_s[0]),
        }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
