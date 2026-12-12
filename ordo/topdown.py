"""Top-down raster of a cloud and camera path in a stated plan basis."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

_BACKGROUND = (32, 32, 36)  # unobserved cells keep this colour
_MARGIN_PX = 48
_MAX_SIDE_PX = 2000
_MIN_PIXEL_M = 0.005


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanBasis:
    """Orthonormal map axes in world coordinates; `up` points away from the floor.

    A plan coordinate is (p·right, p·forward); height is p·up − floor_offset_m.
    """

    right: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    floor_offset_m: float


@dataclass(frozen=True, slots=True, kw_only=True)
class TopDownImage:
    """Where the PNG maps plan metres: pixel = (x − origin_x) / pixel_m, flipped in y."""

    path: Path
    pixel_m: float
    width_px: int
    height_px: int
    plan_origin_m: tuple[float, float]
    height_window_m: tuple[float, float]
    points_drawn: int


def plan_basis(up: NDArray[np.float64], *, floor_offset_m: float) -> PlanBasis:
    """Complete `up` to a right-handed basis; `right` is world X (or Z) projected."""
    up = up / np.linalg.norm(up)
    seed = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    right = seed - (seed @ up) * up
    right /= np.linalg.norm(right)
    forward = np.cross(up, right)
    return PlanBasis(
        right=_tuple(right),
        forward=_tuple(forward),
        up=_tuple(up),
        floor_offset_m=floor_offset_m,
    )


def render_top_down(
    path: Path,
    *,
    points_m: NDArray[np.float64],
    colours: NDArray[np.uint8] | None,
    camera_path_m: NDArray[np.float64],
    basis: PlanBasis,
    height_window_m: tuple[float, float],
    title: str,
    unit_label: str = "m",
) -> TopDownImage:
    """Write a PNG viewed from +up: the highest in-window point colours each cell.

    Points outside `height_window_m` (e.g. ceiling) are not drawn. Without
    colours, cells are shaded by height. Draws the path (start green, end red)
    and a scale bar labelled in `unit_label` (inputs in other units, e.g.
    unscaled SfM units, keep the `_m` parameter names but must say so here).
    """
    axes = np.array([basis.right, basis.forward, basis.up])
    plan = points_m @ axes.T
    plan[:, 2] -= basis.floor_offset_m
    keep = (plan[:, 2] >= height_window_m[0]) & (plan[:, 2] <= height_window_m[1])
    plan = plan[keep]
    cam = camera_path_m @ axes.T
    extent = np.vstack([plan[:, :2], cam[:, :2]]) if len(plan) else cam[:, :2]
    low, high = extent.min(axis=0), extent.max(axis=0)
    pixel_m = max(
        _MIN_PIXEL_M, float((high - low).max()) / (_MAX_SIDE_PX - 2 * _MARGIN_PX)
    )
    width = int(np.ceil((high[0] - low[0]) / pixel_m)) + 2 * _MARGIN_PX + 1
    height = int(np.ceil((high[1] - low[1]) / pixel_m)) + 2 * _MARGIN_PX + 1

    def to_px(xy: NDArray[np.float64]) -> NDArray[np.int64]:
        col = np.floor((xy[:, 0] - low[0]) / pixel_m).astype(np.int64) + _MARGIN_PX
        row = (
            height
            - 1
            - _MARGIN_PX
            - np.floor((xy[:, 1] - low[1]) / pixel_m).astype(np.int64)
        )
        return np.column_stack((col, row))

    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = _BACKGROUND
    if len(plan):
        if colours is not None:
            shade = colours[keep]
        else:
            t = (plan[:, 2] - height_window_m[0]) / (
                height_window_m[1] - height_window_m[0]
            )
            shade = (np.column_stack((t, 0.6 + 0.0 * t, 1 - t)) * 230 + 25).astype(
                np.uint8
            )
        px = to_px(plan[:, :2])
        cell = px[:, 1] * width + px[:, 0]
        order = np.lexsort((plan[:, 2], cell))  # by cell, then height ascending
        last = np.r_[cell[order][1:] != cell[order][:-1], True]
        top = order[last]
        canvas.reshape(-1, 3)[cell[top]] = shade[top]
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    track = [tuple(int(v) for v in p) for p in to_px(cam[:, :2])]
    if len(track) > 1:
        draw.line(track, fill=(255, 210, 0), width=3)
    for (x, y), colour in ((track[0], (0, 220, 90)), (track[-1], (255, 60, 60))):
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colour, outline=(0, 0, 0))
    bar_m = _nice_length(0.25 * (width - 2 * _MARGIN_PX) * pixel_m)
    bar_px = int(round(bar_m / pixel_m))
    x0, y0 = _MARGIN_PX, height - _MARGIN_PX // 2
    draw.rectangle((x0, y0 - 4, x0 + bar_px, y0), fill=(255, 255, 255))
    draw.text(
        (x0 + bar_px + 8, y0 - 12), f"{bar_m:g} {unit_label}", fill=(255, 255, 255)
    )
    draw.text((_MARGIN_PX, 12), title, fill=(255, 255, 255))
    image.save(path, format="PNG")
    return TopDownImage(
        path=path,
        pixel_m=pixel_m,
        width_px=width,
        height_px=height,
        plan_origin_m=(float(low[0]), float(low[1])),
        height_window_m=height_window_m,
        points_drawn=int(len(plan)),
    )


def _nice_length(target_m: float) -> float:
    for value in (10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05):
        if value <= target_m:
            return value
    return 0.05


def _tuple(v: NDArray[np.float64]) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))
