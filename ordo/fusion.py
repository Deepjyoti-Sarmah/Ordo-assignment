"""Voxel fusion of projected depth points: centroid, mean colour, view support.

Only observed points are averaged within a voxel; empty voxels stay empty, so
gaps in coverage remain gaps (no interpolation or densification).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# 21 signed bits per axis: ±1,048,575 voxels (±10 km at 1 cm) per axis.
_BITS = 21
_OFFSET = 1 << (_BITS - 1)


@dataclass(frozen=True, slots=True, kw_only=True)
class VoxelCloud:
    """Fused cloud in the input's world frame and metres.

    `xyz_m` (N, 3) float64 holds each voxel's centroid of contributing points.
    `rgb` (N, 3) uint8 is their mean colour, or None when no colour was given.
    `view_support` (N,) counts distinct frames contributing to the voxel.
    `point_support` (N,) counts contributing depth samples. Arrays are owned
    by the record and read-only.
    """

    voxel_size_m: float
    xyz_m: NDArray[np.float64]
    rgb: NDArray[np.uint8] | None
    view_support: NDArray[np.int64]
    point_support: NDArray[np.int64]


class VoxelAccumulator:
    """Accumulate frames one at a time; memory scales with occupied voxels per frame.

    Colour must be supplied for every frame or for none.
    """

    def __init__(self, *, voxel_size_m: float) -> None:
        if not voxel_size_m > 0:
            raise ValueError("voxel size must be positive")
        self._size = voxel_size_m
        self._parts: list[
            tuple[
                NDArray[np.int64],
                NDArray[np.float64],
                NDArray[np.float64] | None,
                NDArray[np.int64],
            ]
        ] = []
        self._coloured: bool | None = None

    def add_frame(
        self, xyz_m: NDArray[np.float64], *, rgb: NDArray[np.uint8] | None
    ) -> None:
        """Add one frame's (N, 3) world points and optional (N, 3) colours."""
        coloured = rgb is not None
        if self._coloured is None:
            self._coloured = coloured
        if coloured != self._coloured:
            raise ValueError("colour must be given for every frame or none")
        if rgb is not None and rgb.shape != xyz_m.shape:
            raise ValueError("rgb must align with xyz")
        if len(xyz_m) == 0:
            return
        keys = _keys(xyz_m, self._size)
        unique, inverse = np.unique(keys, return_inverse=True)
        sums = _group_sum(inverse, xyz_m, len(unique))
        colour = (
            _group_sum(inverse, rgb.astype(np.float64), len(unique))
            if rgb is not None
            else None
        )
        counts = np.bincount(inverse, minlength=len(unique)).astype(np.int64)
        self._parts.append((unique, sums, colour, counts))

    def result(self) -> VoxelCloud:
        """Merge frames; voxels are returned in key order (deterministic)."""
        if not self._parts:
            empty = np.zeros((0, 3))
            return VoxelCloud(
                voxel_size_m=self._size,
                xyz_m=empty,
                rgb=np.zeros((0, 3), np.uint8) if self._coloured else None,
                view_support=np.zeros(0, np.int64),
                point_support=np.zeros(0, np.int64),
            )
        keys = np.concatenate([part[0] for part in self._parts])
        unique, inverse = np.unique(keys, return_inverse=True)
        n = len(unique)
        sums = _group_sum(inverse, np.concatenate([p[1] for p in self._parts]), n)
        counts = np.bincount(
            inverse, weights=np.concatenate([p[3] for p in self._parts]), minlength=n
        ).astype(np.int64)
        views = np.bincount(inverse, minlength=n).astype(np.int64)
        rgb: NDArray[np.uint8] | None = None
        colours = [p[2] for p in self._parts]
        if all(c is not None for c in colours):
            colour_sums = _group_sum(
                inverse, np.concatenate([c for c in colours if c is not None]), n
            )
            rgb = np.clip(np.rint(colour_sums / counts[:, None]), 0, 255).astype(
                np.uint8
            )
            rgb.setflags(write=False)
        xyz = sums / counts[:, None]
        for array in (xyz, views, counts):
            array.setflags(write=False)
        return VoxelCloud(
            voxel_size_m=self._size,
            xyz_m=xyz,
            rgb=rgb,
            view_support=views,
            point_support=counts,
        )


def _keys(xyz_m: NDArray[np.float64], size: float) -> NDArray[np.int64]:
    index = np.floor(xyz_m / size).astype(np.int64) + _OFFSET
    if index.min() < 0 or index.max() >= 1 << _BITS:
        raise ValueError("points exceed the voxel index range")
    return (index[:, 0] << (2 * _BITS)) | (index[:, 1] << _BITS) | index[:, 2]


def _group_sum(
    inverse: NDArray[np.intp], values: NDArray[np.float64], n: int
) -> NDArray[np.float64]:
    return np.column_stack(
        [np.bincount(inverse, weights=values[:, c], minlength=n) for c in range(3)]
    )
