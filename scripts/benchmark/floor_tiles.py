#!/usr/bin/env python3
"""Measure the floor-tile pitch of Ordo's supermarket map in SfM units.

The floor is laid in square-ish tiles with faint grout lines. If the tile
pitch can be measured in SfM units, a standard tile size (metres) turns it
into metres per SfM unit, independently of the priors in `scale_priors.py`.

Two independent measurements, both in the floor-aligned output frame of
`ordo sfm` (+Z up, floor at z = 0, SfM units):

* cloud: floor points (|z| small) of a walk's coloured cloud are binned into a
  top-down intensity raster; the grid pitch is measured in square windows.
* images: each sampled frame is warped to a top-down view of the plane z = 0
  using its `camera_to_world` pose and OpenCV-fisheye intrinsics; the grid
  pitch is measured per frame.

The pitch estimator (`measure_grid`) is shared: the raster is high-passed,
then for every orientation it is projected onto the axis normal to one
family of grout lines, and the profile's autocorrelation gives the period
(the smallest lag near the best correlation, so 2P is not mistaken for P).
The best-correlated orientation gives axis A; axis B is searched within a
few degrees of A + 90°. Grout lines form a near-delta comb, whose spectrum
has strong high harmonics; autocorrelation is not misled by them the way a
periodogram peak is.

Run (reads private run outputs; writes JSON only, never images):
    uv run --locked python scripts/benchmark/floor_tiles.py \
        --run .orchestration/ordo-run \
        --output .orchestration/score-gaps/floor-tiles
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

# Accepted range for the existing ESTIMATED scale (docs/validation/scale.md).
PRIOR_SCALE_M_PER_UNIT = 1.78
PRIOR_SCALE_95 = (1.54, 2.05)
# Standard floor tiles, metres (nominal pitch = tile + grout; grout ≈ 2-5 mm is
# within the measurement spread and is ignored).
CANDIDATE_TILES_M: tuple[float, ...] = (0.30, 0.40, 0.45, 0.50, 0.60, 0.61, 0.80, 1.00)
WALKS: tuple[str, ...] = ("mono", "stereo_gs", "stereo_rs")

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class FisheyeIntrinsics:
    """OpenCV fisheye: pixel = K · distort(x/z, y/z); camera +X right, +Y down, +Z forward."""

    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple[float, float, float, float]
    width_px: int
    height_px: int


@dataclass(frozen=True, slots=True)
class FloorRaster:
    """Top-down raster of the plane z = 0.

    `values[i, j]` covers world x = x0 + (j + 0.5)·cell, y = y0 + (i + 0.5)·cell
    (row index grows with +y). `valid` marks cells with data. Units: SfM units
    (or whatever unit the inputs use). Arrays are owned by the record.
    """

    values: FloatArray
    valid: BoolArray
    cell: float
    x0: float
    y0: float


@dataclass(frozen=True, slots=True)
class AxisPitch:
    angle_deg: (
        float  # direction of the projection axis (normal to the grout lines), world xy
    )
    pitch: float  # same unit as the raster cell
    strength: float  # Pearson autocorrelation of the profile at `pitch` (0 = none, 1 = perfect)


@dataclass(frozen=True, slots=True)
class GridMeasurement:
    a: AxisPitch  # strongest axis
    b: AxisPitch  # strongest axis within a few degrees of a + 90°


# ---------------------------------------------------------------- estimator


def _masked_blur(values: FloatArray, valid: BoolArray, sigma: float) -> FloatArray:
    w = valid.astype(np.float64)
    num = cv2.GaussianBlur(values * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return np.asarray(num, dtype=np.float64) / np.maximum(
        np.asarray(den, dtype=np.float64), 1e-6
    )


def high_pass(raster: FloorRaster, *, max_pitch: float) -> FloatArray:
    """Remove shading slower than ~max_pitch (keeps >70% of the grid fundamental) and clip highlights; 0 where invalid."""
    sigma = max(1.0, 0.25 * max_pitch / raster.cell)
    v = raster.values - _masked_blur(raster.values, raster.valid, sigma)
    # Light smoothing to suppress per-cell noise (grout lines are wider than a cell
    # after fisheye blur or voxelisation).
    v = _masked_blur(v, raster.valid, 1.0)
    inside = v[raster.valid]
    if inside.size == 0:
        return np.zeros_like(v)
    med = float(np.median(inside))
    mad = float(np.median(np.abs(inside - med))) * 1.4826 + 1e-9
    v = np.clip((v - med) / mad, -3.0, 3.0)
    v[~raster.valid] = 0.0
    return v


def _profile(
    hp: FloatArray, valid: BoolArray, angle_deg: float
) -> tuple[FloatArray, FloatArray]:
    """Mean of `hp` along lines normal to `angle_deg`; returns (profile, row weight)."""
    h, w = hp.shape
    # Rotate so that the axis at `angle_deg` (in x-right/y-row coordinates)
    # maps onto the row axis; rows of the rotated image then index position
    # along that axis.
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 90.0 + angle_deg, 1.0)
    diag = int(math.ceil(math.hypot(h, w)))
    rot[0, 2] += (diag - w) / 2.0
    rot[1, 2] += (diag - h) / 2.0
    r = np.asarray(
        cv2.warpAffine(hp, rot, (diag, diag), flags=cv2.INTER_LINEAR), np.float64
    )
    m = np.asarray(
        cv2.warpAffine(
            valid.astype(np.float64), rot, (diag, diag), flags=cv2.INTER_LINEAR
        ),
        np.float64,
    )
    count = m.sum(axis=1)
    prof = r.sum(axis=1) / np.maximum(count, 1e-6)
    return prof, count


def _autocorr_pitch(
    prof: FloatArray,
    weight: FloatArray,
    cell: float,
    *,
    min_pitch: float,
    max_pitch: float,
) -> tuple[float, float]:
    """(pitch, correlation) of the profile's fundamental period.

    Pearson correlation between the profile and itself shifted by each lag
    in [min_pitch, max_pitch], over rows that are well covered in both. A
    grid of period P correlates at P, 2P, ...; the smallest lag within 85%
    of the best correlation is the fundamental (guards against picking 2P).
    Returns (nan, 0) when the profile is too short.
    """
    peak_w = float(weight.max()) if weight.size else 0.0
    ok = weight >= 0.25 * peak_w if peak_w > 0 else np.zeros(weight.shape, bool)
    lo = max(1, int(math.floor(min_pitch / cell)))
    hi = int(math.ceil(max_pitch / cell))
    if int(ok.sum()) < 2 * hi:
        return math.nan, 0.0
    p = np.where(ok, prof, 0.0)
    m = ok.astype(np.float64)
    lags = np.arange(lo - 1, hi + 2)
    corr = np.zeros(len(lags))
    for n, lag in enumerate(lags):
        a, b = p[: len(p) - lag], p[lag:]
        both = m[: len(m) - lag] * m[lag:]
        cnt = float(both.sum())
        if cnt < 2 * hi:
            continue
        am = float((a * both).sum()) / cnt
        bm = float((b * both).sum()) / cnt
        da, db = (a - am) * both, (b - bm) * both
        den = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
        corr[n] = float((da * db).sum()) / den if den > 0 else 0.0
    inner = range(1, len(lags) - 1)
    maxima = [
        n
        for n in inner
        if corr[n] >= corr[n - 1] and corr[n] >= corr[n + 1] and corr[n] > 0
    ]
    if not maxima:
        return math.nan, 0.0
    best = max(corr[n] for n in maxima)
    n = min(k for k in maxima if corr[k] >= 0.85 * best)
    y0, y1, y2 = float(corr[n - 1]), float(corr[n]), float(corr[n + 1])
    den = y0 - 2.0 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    return (float(lags[n]) + off) * cell, y1


def measure_grid(
    raster: FloorRaster,
    *,
    min_pitch: float,
    max_pitch: float,
    angle_step_deg: float = 2.0,
) -> GridMeasurement | None:
    """Dominant grid pitch along two near-perpendicular axes, in raster units.

    Returns None if fewer than 64 valid cells. Angles are in the raster's
    world xy frame, degrees in [0, 180). `strength` is a correlation in
    [-1, 1]; callers choose their own acceptance threshold.
    """
    if int(raster.valid.sum()) < 64:
        return None
    hp = high_pass(raster, max_pitch=max_pitch)

    def score(angle: float) -> AxisPitch:
        prof, weight = _profile(hp, raster.valid, angle)
        pitch, corr = _autocorr_pitch(
            prof, weight, raster.cell, min_pitch=min_pitch, max_pitch=max_pitch
        )
        return AxisPitch(angle % 180.0, pitch, corr)

    coarse = [score(a) for a in np.arange(0.0, 180.0, angle_step_deg)]
    best = max(coarse, key=lambda ap: ap.strength)
    fine = [
        score(best.angle_deg + d)
        for d in np.arange(-angle_step_deg, angle_step_deg, 0.25)
    ]
    a = max(fine, key=lambda ap: ap.strength)
    ortho = [score(a.angle_deg + 90.0 + d) for d in np.arange(-5.0, 5.01, 0.5)]
    b = max(ortho, key=lambda ap: ap.strength)
    return GridMeasurement(a, b)


# ---------------------------------------------------------------- rasters


def rasterize_floor_points(
    xy: FloatArray, intensity: FloatArray, *, cell: float, min_points: int = 1
) -> FloorRaster:
    """Mean intensity per cell of floor points (N×2 world xy, N intensities)."""
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) != len(intensity) or len(xy) == 0:
        raise ValueError("rasterize_floor_points needs N×2 xy and N intensities, N > 0")
    x0, y0 = float(xy[:, 0].min()), float(xy[:, 1].min())
    j = ((xy[:, 0] - x0) / cell).astype(np.int64)
    i = ((xy[:, 1] - y0) / cell).astype(np.int64)
    h, w = int(i.max()) + 1, int(j.max()) + 1
    flat = i * w + j
    cnt = np.bincount(flat, minlength=h * w).reshape(h, w).astype(np.float64)
    tot = np.bincount(flat, weights=intensity, minlength=h * w).reshape(h, w)
    valid = cnt >= min_points
    values = np.where(valid, tot / np.maximum(cnt, 1.0), 0.0)
    return FloorRaster(values, valid, cell, x0, y0)


def crop_raster(r: FloorRaster, i0: int, j0: int, size: int) -> FloorRaster:
    return FloorRaster(
        r.values[i0 : i0 + size, j0 : j0 + size].copy(),
        r.valid[i0 : i0 + size, j0 : j0 + size].copy(),
        r.cell,
        r.x0 + j0 * r.cell,
        r.y0 + i0 * r.cell,
    )


def project_fisheye(
    intr: FisheyeIntrinsics, cam_points: FloatArray
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Pixel u, v for camera-frame points (N×3); `ok` is in front and inside the image."""
    z = cam_points[:, 2]
    zs = np.where(z > 1e-9, z, 1e-9)
    x, y = cam_points[:, 0] / zs, cam_points[:, 1] / zs
    r = np.hypot(x, y)
    th = np.arctan(r)
    k1, k2, k3, k4 = intr.k
    th2 = th * th
    thd = th * (1 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
    s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
    u = intr.fx * x * s + intr.cx
    v = intr.fy * y * s + intr.cy
    ok = (
        (z > 1e-3)
        & (u >= 0)
        & (u <= intr.width_px - 1)
        & (v >= 0)
        & (v <= intr.height_px - 1)
    )
    return u, v, ok


def warp_image_to_floor(
    gray: NDArray[np.uint8] | FloatArray,
    camera_to_world: FloatArray,
    intr: FisheyeIntrinsics,
    *,
    centre_xy: tuple[float, float],
    half_extent: float,
    cell: float,
    max_ray_ratio: float = 4.0,
    image_blur_px: float = 0.0,
) -> FloorRaster:
    """Top-down view of z = 0 around `centre_xy` from one fisheye image.

    `camera_to_world` is 4×4 with world = T @ camera (camera +Z forward).
    Cells are invalid where the ray is behind the camera, leaves the image,
    or meets the floor further than `max_ray_ratio` × camera height away
    (resolution there is too coarse for grout lines). `image_blur_px` > 0
    applies a Gaussian blur in the image first (suppresses JPEG 8×8 blocks).
    """
    t = camera_to_world[:3, 3]
    rot = camera_to_world[:3, :3]
    n = int(round(2 * half_extent / cell))
    x0, y0 = centre_xy[0] - half_extent, centre_xy[1] - half_extent
    xs = x0 + (np.arange(n) + 0.5) * cell
    ys = y0 + (np.arange(n) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    world = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    cam = (world - t) @ rot  # row-vector form of rot.T @ (p - t)
    u, v, ok = project_fisheye(intr, cam)
    dist = np.linalg.norm(world - t, axis=1)
    ok &= dist <= max_ray_ratio * max(float(t[2]), 1e-6)
    mu = np.where(ok, u, -1.0).reshape(n, n).astype(np.float32)
    mv = np.where(ok, v, -1.0).reshape(n, n).astype(np.float32)
    img = np.asarray(gray, dtype=np.float32)
    if image_blur_px > 0:
        img = np.asarray(cv2.GaussianBlur(img, (0, 0), image_blur_px), np.float32)
    out = np.asarray(
        cv2.remap(img, mu, mv, cv2.INTER_LINEAR, borderValue=0.0), np.float64
    )
    return FloorRaster(out, ok.reshape(n, n), cell, x0, y0)


@dataclass(frozen=True, slots=True)
class Occupancy:
    """Top-down obstacle heights: `top_z[i, j]` is the highest point above the floor
    band in cell (x0 + j·cell, y0 + i·cell), or -inf where empty. Owned array."""

    top_z: FloatArray
    cell: float
    x0: float
    y0: float


def occupancy_from_points(
    xyz: FloatArray,
    *,
    cell: float,
    z_min: float,
    z_max: float,
    min_points: int = 15,
    dilate_cells: int = 1,
) -> Occupancy:
    """Obstacle heights from cloud points with z_min < z < z_max (world frame, +Z up).

    A cell counts as occupied only with at least `min_points` such points, so
    isolated stereo outliers over the open floor do not mask it.
    """
    pts = xyz[(xyz[:, 2] > z_min) & (xyz[:, 2] < z_max)]
    if len(pts) == 0:
        return Occupancy(np.full((1, 1), -np.inf), cell, 0.0, 0.0)
    x0, y0 = float(pts[:, 0].min()) - cell, float(pts[:, 1].min()) - cell
    j = ((pts[:, 0] - x0) / cell).astype(np.int64)
    i = ((pts[:, 1] - y0) / cell).astype(np.int64)
    top = np.full((int(i.max()) + 2, int(j.max()) + 2), -np.inf)
    np.maximum.at(top, (i, j), pts[:, 2])
    counts = np.zeros(top.shape, np.int64)
    np.add.at(counts, (i, j), 1)
    top[counts < min_points] = -np.inf
    if dilate_cells > 0:
        k = np.ones((2 * dilate_cells + 1, 2 * dilate_cells + 1), np.uint8)
        filled = np.where(np.isfinite(top), top, -1.0).astype(np.float32)
        grown = np.asarray(cv2.dilate(filled, k), np.float64)
        top = np.where(grown > 0, grown, -np.inf)
    return Occupancy(top, cell, x0, y0)


def visible_floor_mask(
    raster: FloorRaster, camera_xyz: FloatArray, occ: Occupancy, *, samples: int = 32
) -> BoolArray:
    """True where the straight ray from the camera to the floor cell clears every obstacle.

    The ray at fraction f of the way (f in (0, 1]) is at height h·(1 - f); an
    occupancy cell blocks it if its top is at or above that height. The floor
    cell itself (f = 1) is blocked by any obstacle.
    """
    h, w = raster.valid.shape
    xs: FloatArray = raster.x0 + (np.arange(w, dtype=np.float64) + 0.5) * raster.cell
    ys: FloatArray = raster.y0 + (np.arange(h, dtype=np.float64) + 0.5) * raster.cell
    gx, gy = np.meshgrid(xs, ys)
    cx, cy = float(camera_xyz[0]), float(camera_xyz[1])
    cam_h = float(camera_xyz[2])
    ok = np.ones((h, w), bool)
    oh, ow = occ.top_z.shape
    for f in np.linspace(1.0 / samples, 1.0, samples):
        px = cx + float(f) * (gx - cx)
        py = cy + float(f) * (gy - cy)
        j = np.floor((px - occ.x0) / occ.cell).astype(np.int64)
        i = np.floor((py - occ.y0) / occ.cell).astype(np.int64)
        inside = (i >= 0) & (i < oh) & (j >= 0) & (j < ow)
        top = np.full((h, w), -np.inf)
        top[inside] = occ.top_z[i[inside], j[inside]]
        ok &= ~(top >= cam_h * (1.0 - f) - 1e-9)
    return ok


# ---------------------------------------------------------------- real data


def _dict(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    # Decoded JSON: keys and values are narrowed by the callers.
    items: dict[object, object] = value  # pyright: ignore[reportUnknownVariableType]
    return {str(k): v for k, v in items.items()}


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list")
    return list(value)  # pyright: ignore[reportUnknownArgumentType]


def _floats(value: object, where: str) -> list[float]:
    out: list[float] = []
    for x in _list(value, where):
        if not isinstance(x, (int, float)):
            raise ValueError(f"{where}: expected numbers")
        out.append(float(x))
    return out


@dataclass(frozen=True, slots=True)
class FramePose:
    image: str  # relative to the images root
    camera_to_world: FloatArray


def read_ledger(path: Path) -> tuple[FisheyeIntrinsics, list[FramePose]]:
    """Reference-view intrinsics and per-frame poses from an `ordo sfm` ledger.json."""
    root = _dict(json.loads(path.read_text(encoding="utf-8")), str(path))
    intrinsics = _dict(root.get("intrinsics"), f"{path}: intrinsics")
    view = "left" if "left" in intrinsics else next(iter(intrinsics))
    rec = _dict(intrinsics[view], f"{path}: intrinsics.{view}")
    if rec.get("model") != "OPENCV_FISHEYE":
        raise ValueError(f"{path}: view {view} is not OPENCV_FISHEYE")
    p = _floats(rec.get("params"), f"{path}: params")
    size = _floats(rec.get("size_px"), f"{path}: size_px")
    if len(p) != 8 or len(size) != 2:
        raise ValueError(f"{path}: fisheye needs 8 params and 2 sizes")
    intr = FisheyeIntrinsics(
        p[0], p[1], p[2], p[3], (p[4], p[5], p[6], p[7]), int(size[0]), int(size[1])
    )
    frames: list[FramePose] = []
    for k, f in enumerate(_list(root.get("frames"), f"{path}: frames")):
        views = _dict(_dict(f, f"{path}: frame {k}").get("views"), f"{path}: frame {k}")
        if view not in views:
            continue
        v = _dict(views[view], f"{path}: frame {k} {view}")
        image = v.get("image")
        pose = _dict(v.get("pose"), f"{path}: frame {k} pose")
        rows = [
            _floats(r, f"{path}: frame {k} pose")
            for r in _list(pose.get("camera_to_world"), "")
        ]
        mat = np.array(rows, dtype=np.float64)
        if (
            not isinstance(image, str)
            or mat.shape != (4, 4)
            or not np.all(np.isfinite(mat))
        ):
            raise ValueError(
                f"{path}: frame {k}: bad image name or 4×4 camera_to_world"
            )
        frames.append(FramePose(image, mat))
    return intr, frames


def read_ply_xyz_gray(path: Path) -> tuple[FloatArray, FloatArray]:
    """xyz (N×3) and grey intensity (mean of RGB, 0-255) of a binary little-endian PLY."""
    data = path.read_bytes()
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply\n") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    header = data[:end].decode("ascii", errors="replace").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    types = {
        "float": "<f4",
        "double": "<f8",
        "uchar": "u1",
        "ushort": "<u2",
        "int": "<i4",
        "uint": "<u4",
    }
    fields: list[tuple[str, str]] = []
    count, in_vertex = 0, False
    for line in header:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            count, in_vertex = int(parts[2]), True
        elif parts[:1] == ["element"]:
            in_vertex = False
        elif in_vertex and len(parts) == 3 and parts[0] == "property":
            if parts[1] not in types:
                raise ValueError(f"{path}: unsupported property type {parts[1]}")
            fields.append((parts[2], types[parts[1]]))
    names = {n for n, _ in fields}
    if not {"x", "y", "z", "red", "green", "blue"} <= names:
        raise ValueError(f"{path}: needs x, y, z, red, green, blue")
    vert = np.frombuffer(
        data[end + len("end_header\n") :], dtype=np.dtype(fields), count=count
    )
    xyz = np.column_stack([vert["x"], vert["y"], vert["z"]]).astype(np.float64)
    gray = (vert["red"].astype(np.float64) + vert["green"] + vert["blue"]) / 3.0
    return xyz, gray


@dataclass(frozen=True, slots=True)
class Sample:
    """One accepted grid measurement (a cloud window or one frame)."""

    source: str
    pitch_a: float
    pitch_b: float
    angle_a_deg: float
    angle_b_deg: float
    strength_a: float
    strength_b: float


@dataclass(frozen=True, slots=True)
class PitchSummary:
    method: str
    walk: str
    attempted: int
    accepted: int
    pitch_small: float | None  # median of min(pitch_a, pitch_b), SfM units
    pitch_large: float | None
    pitch_small_iqr: tuple[float, float] | None
    pitch_large_iqr: tuple[float, float] | None
    pitch_all: float | None  # median over both axes pooled
    pitch_all_iqr: tuple[float, float] | None
    angle_spread_deg: float | None  # circular IQR-ish spread of axis-a angle mod 90


def summarise(
    method: str, walk: str, attempted: int, samples: Sequence[Sample]
) -> PitchSummary:
    if not samples:
        return PitchSummary(
            method, walk, attempted, 0, None, None, None, None, None, None, None
        )
    small = np.array([min(s.pitch_a, s.pitch_b) for s in samples])
    large = np.array([max(s.pitch_a, s.pitch_b) for s in samples])
    both = np.concatenate([small, large])

    def iqr(a: FloatArray) -> tuple[float, float]:
        q1, q3 = np.percentile(a, [25, 75])
        return round(float(q1), 4), round(float(q3), 4)

    ang = np.array([s.angle_a_deg % 90.0 for s in samples]) * (4.0 * math.pi / 180.0)
    mean_ang = math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean()))
    dev = np.abs((ang - mean_ang + math.pi) % (2 * math.pi) - math.pi) * (
        180.0 / (4.0 * math.pi)
    )
    return PitchSummary(
        method,
        walk,
        attempted,
        len(samples),
        round(float(np.median(small)), 4),
        round(float(np.median(large)), 4),
        iqr(small),
        iqr(large),
        round(float(np.median(both)), 4),
        iqr(both),
        round(float(np.median(dev)), 2),
    )


def local_floor_mask(
    xyz: FloatArray,
    *,
    coarse_cell: float = 0.25,
    search: float = 0.2,
    band: float = 0.02,
) -> BoolArray:
    """Points within ±band of the local floor height.

    The fitted plane z = 0 is a global fit; the local floor under the walks sits
    a few hundredths of a unit off it (docs/validation/scale.md). The local
    floor of each coarse cell is the median z of points with |z| < search.
    """
    low = np.abs(xyz[:, 2]) < search
    pts = xyz[low]
    keep = np.zeros(len(xyz), bool)
    if len(pts) == 0:
        return keep
    j = np.floor(pts[:, 0] / coarse_cell).astype(np.int64)
    i = np.floor(pts[:, 1] / coarse_cell).astype(np.int64)
    key = (i - i.min()) * (int(j.max() - j.min()) + 1) + (j - j.min())
    order = np.argsort(key, kind="stable")
    sk = key[order]
    starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
    ends = np.r_[starts[1:], len(sk)]
    floor_z = np.empty(len(pts))
    for a, b in zip(starts, ends, strict=True):
        idx = order[a:b]
        floor_z[idx] = float(np.median(pts[idx, 2]))
    keep[np.flatnonzero(low)] = np.abs(pts[:, 2] - floor_z) <= band
    return keep


def cloud_samples(
    xyz: FloatArray,
    gray: FloatArray,
    *,
    cell: float,
    window: float,
    min_pitch: float,
    max_pitch: float,
    min_strength: float,
    min_valid_fraction: float = 0.3,
) -> tuple[int, list[Sample]]:
    floor = local_floor_mask(xyz)
    raster = rasterize_floor_points(xyz[floor, :2], gray[floor], cell=cell)
    size = int(round(window / cell))
    h, w = raster.valid.shape
    attempted = 0
    out: list[Sample] = []
    for i0 in range(0, h - size + 1, size // 2):
        for j0 in range(0, w - size + 1, size // 2):
            win = crop_raster(raster, i0, j0, size)
            if win.valid.mean() < min_valid_fraction:
                continue
            attempted += 1
            g = measure_grid(win, min_pitch=min_pitch, max_pitch=max_pitch)
            if g is None or not _accepted(g, min_strength):
                continue
            out.append(_sample(f"window x={win.x0:.2f} y={win.y0:.2f}", g))
    return attempted, out


def image_samples(
    intr: FisheyeIntrinsics,
    frames: Sequence[FramePose],
    images_root: Path,
    occupancy: Occupancy,
    *,
    cell_per_height: float,
    min_pitch: float,
    max_pitch: float,
    min_strength: float,
    min_valid_fraction: float = 0.15,
) -> tuple[int, list[Sample]]:
    attempted = 0
    out: list[Sample] = []
    for fr in frames:
        t = fr.camera_to_world[:3, 3]
        h = float(t[2])
        fwd = fr.camera_to_world[:3, 2].copy()
        fwd[2] = 0.0
        norm = float(np.linalg.norm(fwd))
        if h <= 0 or norm < 1e-6:
            continue
        fwd /= norm
        # Square floor patch from ~0.3 h to ~3.3 h ahead of the camera.
        half = 1.5 * h
        centre = (float(t[0] + fwd[0] * 1.8 * h), float(t[1] + fwd[1] * 1.8 * h))
        img = cv2.imread(str(images_root / fr.image), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"{images_root / fr.image}: unreadable image")
        r = warp_image_to_floor(
            np.asarray(img, np.uint8),
            fr.camera_to_world,
            intr,
            centre_xy=centre,
            half_extent=half,
            cell=cell_per_height * h,
            image_blur_px=1.5,
        )
        valid = r.valid & visible_floor_mask(r, t, occupancy)
        if valid.mean() < min_valid_fraction:
            continue
        attempted += 1
        g = measure_grid(
            FloorRaster(r.values, valid, r.cell, r.x0, r.y0),
            min_pitch=min_pitch,
            max_pitch=max_pitch,
        )
        if g is None or not _accepted(g, min_strength):
            continue
        out.append(_sample(fr.image, g))
    return attempted, out


def _accepted(g: GridMeasurement, min_strength: float) -> bool:
    """Both axes found a finite period with at least `min_strength` correlation."""
    finite = math.isfinite(g.a.pitch) and math.isfinite(g.b.pitch)
    return finite and min(g.a.strength, g.b.strength) >= min_strength


def _sample(source: str, g: GridMeasurement) -> Sample:
    return Sample(
        source,
        round(g.a.pitch, 5),
        round(g.b.pitch, 5),
        round(g.a.angle_deg, 2),
        round(g.b.angle_deg, 2),
        round(g.a.strength, 2),
        round(g.b.strength, 2),
    )


def pitch_clustering(
    samples: Sequence[Sample],
    min_pitch: float,
    max_pitch: float,
    *,
    half_width_log: float = 0.06,
) -> dict[str, float | int | None]:
    """How concentrated the pooled two-axis pitches are, against a no-grid null.

    Counts pitches inside the densest ±6% (log) window and compares with the
    count expected if pitches were spread evenly in log over the search range,
    which is what noise produces. A real grid should put most samples in one
    window.
    """
    pitches = np.array([p for s in samples for p in (s.pitch_a, s.pitch_b)], np.float64)
    if pitches.size == 0:
        return {
            "n": 0,
            "densest_centre": None,
            "densest_count": 0,
            "uniform_expectation": 0.0,
        }
    lp = np.log(pitches)
    counts = (np.abs(lp[:, None] - lp[None, :]) < half_width_log).sum(axis=1)
    k = int(np.argmax(counts))
    expect = pitches.size * 2 * half_width_log / math.log(max_pitch / min_pitch)
    return {
        "n": int(pitches.size),
        "densest_centre": round(float(pitches[k]), 4),
        "densest_count": int(counts[k]),
        "uniform_expectation": round(expect, 2),
    }


def candidate_table(pitch: float) -> list[dict[str, object]]:
    """Implied metres per SfM unit for each standard tile, and whether it fits the prior 95%."""
    lo, hi = PRIOR_SCALE_95
    rows: list[dict[str, object]] = []
    for tile in CANDIDATE_TILES_M:
        s = tile / pitch
        rows.append(
            {"tile_m": tile, "m_per_unit": round(s, 3), "in_prior_95": lo <= s <= hi}
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="ordo sfm output root (has <walk>/ and work/images)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="directory for floor_tiles.json"
    )
    parser.add_argument("--walks", nargs="*", default=list(WALKS))
    parser.add_argument(
        "--cloud-walks", nargs="*", default=["stereo_gs", "stereo_rs", "joint", "mono"]
    )
    parser.add_argument(
        "--frame-step", type=int, default=2, help="use every n-th sampled frame"
    )
    parser.add_argument(
        "--min-pitch", type=float, default=0.12, help="SfM units (≈0.2 m at 1.78)"
    )
    parser.add_argument(
        "--max-pitch", type=float, default=0.75, help="SfM units (≈1.3 m at 1.78)"
    )
    parser.add_argument(
        "--min-strength",
        type=float,
        default=0.6,
        help="autocorrelation needed on both axes; featureless synthetic floors reach ~0.4-0.5",
    )
    args = parser.parse_args(argv)
    cv2.setNumThreads(int(os.environ.get("FLOOR_TILES_THREADS", "4")))

    summaries: list[PitchSummary] = []
    clustering: dict[str, dict[str, float | int | None]] = {}
    samples: dict[str, list[dict[str, object]]] = {}
    clouds: dict[str, tuple[FloatArray, FloatArray]] = {}

    def cloud(walk: str) -> tuple[FloatArray, FloatArray]:
        if walk not in clouds:
            clouds[walk] = read_ply_xyz_gray(args.run / walk / "cloud.ply")
        return clouds[walk]

    for walk in args.cloud_walks:
        xyz, gray = cloud(walk)
        attempted, got = cloud_samples(
            xyz,
            gray,
            cell=0.01,
            window=2.4,
            min_pitch=args.min_pitch,
            max_pitch=args.max_pitch,
            min_strength=-1.0,
        )
        strong = [
            g for g in got if min(g.strength_a, g.strength_b) >= args.min_strength
        ]
        summaries.append(summarise("cloud", walk, attempted, strong))
        clustering[f"cloud/{walk}"] = pitch_clustering(
            got, args.min_pitch, args.max_pitch
        )
        samples[f"cloud/{walk}"] = [asdict(s) for s in got]
        print(summaries[-1], file=sys.stderr)

    # All walks share one output frame, so the dense joint cloud masks obstacles for every walk.
    occupancy = occupancy_from_points(
        cloud("joint")[0], cell=0.03, z_min=0.12, z_max=2.5
    )
    for walk in args.walks:
        intr, frames = read_ledger(args.run / walk / "ledger.json")
        attempted, got = image_samples(
            intr,
            frames[:: args.frame_step],
            args.run / "work" / "images",
            occupancy,
            cell_per_height=1.0 / 200.0,
            min_pitch=args.min_pitch,
            max_pitch=args.max_pitch,
            min_strength=-1.0,
        )
        strong = [
            g for g in got if min(g.strength_a, g.strength_b) >= args.min_strength
        ]
        summaries.append(summarise("images", walk, attempted, strong))
        clustering[f"images/{walk}"] = pitch_clustering(
            got, args.min_pitch, args.max_pitch
        )
        samples[f"images/{walk}"] = [asdict(s) for s in got]
        print(summaries[-1], file=sys.stderr)

    result: dict[str, object] = {
        "units": "SfM units of the floor-aligned output frame (+Z up, floor z = 0)",
        "prior_scale_m_per_unit": PRIOR_SCALE_M_PER_UNIT,
        "prior_scale_95": list(PRIOR_SCALE_95),
        "parameters": {
            "min_pitch": args.min_pitch,
            "max_pitch": args.max_pitch,
            "min_strength": args.min_strength,
            "frame_step": args.frame_step,
        },
        "summaries": [
            {
                **asdict(s),
                "candidates_small": candidate_table(s.pitch_small)
                if s.pitch_small
                else None,
                "candidates_large": candidate_table(s.pitch_large)
                if s.pitch_large
                else None,
            }
            for s in summaries
        ],
        "clustering_all_finite_samples": clustering,
        "samples_all_finite": samples,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "floor_tiles.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
