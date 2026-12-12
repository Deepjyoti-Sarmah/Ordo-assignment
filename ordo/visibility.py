"""What a walk's cameras could see, from its trajectory and depth.

Each sampled camera gets a low-resolution depth buffer. With the capture's
per-frame depth rasters available, the buffer is that frame's own depth
(min-pooled). Otherwise the walk's aggregated cloud stands in: it is splatted
into the buffer, which over-occludes and cannot see moving people. A query point is
``free`` in a frame when the buffer holds a surface clearly *behind* it (the
camera saw through that spot), ``occupied`` when a surface lies at its depth,
and ``occluded`` when something nearer hides it. Empty buffer pixels are
unknown, never free. Because the aggregate also contains surfaces seen only
from other frames, this proxy over-occludes; it errs toward "not observed".
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import minimum_filter

from ordo.registration import voxel_downsample
from ordo.walk_outputs import CameraFrame, FrameId

_BUFFER_WIDTH_PX = 64
_SPLAT_VOXEL_M = 0.05
_MAX_FRAMES = 400
_MIN_DEPTH_M = 0.2
_RENDER_DEPTH_M = 20.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Visibility:
    """Per-point frame lists for one query, in sampled-trajectory order."""

    free: tuple[tuple[FrameId, ...], ...]
    occupied: tuple[tuple[FrameId, ...], ...]


type DepthSource = Callable[[FrameId], NDArray[np.float64] | None]


class VisibilityModel:
    """Depth buffers for up to 400 evenly sampled frames of one walk.

    Owns its buffers; query points must be in the same walk's world frame.
    ``depth_of`` returns a frame's metric depth raster (0 = no return) sized
    like its ``CameraFrame.camera``, or None when the frame has no depth;
    without it the fused-cloud proxy is used. Frames stay in frame-ID order.
    """

    def __init__(
        self,
        frames: tuple[CameraFrame, ...],
        cloud_m: NDArray[np.float64],
        *,
        max_range_m: float,
        depth_of: DepthSource | None = None,
    ) -> None:
        step = max(1, -(-len(frames) // _MAX_FRAMES))
        sampled = sorted(frames[::step], key=lambda frame: frame.frame_id)
        self._max_range_m = max_range_m
        self.per_frame_depth = depth_of is not None
        self._frames: list[CameraFrame] = []
        self._buffers: list[NDArray[np.float64]] = []
        if depth_of is None:
            splat = voxel_downsample(cloud_m, voxel_m=_SPLAT_VOXEL_M)
            for frame in sampled:
                self._frames.append(frame)
                self._buffers.append(self._render(frame, splat))
            return
        for frame in sampled:
            depth_m = depth_of(frame.frame_id)
            if depth_m is None:
                continue
            self._frames.append(frame)
            self._buffers.append(self._pool(frame, depth_m))

    def final_state(
        self, points_m: NDArray[np.float64], *, tolerance_m: float
    ) -> NDArray[np.int8]:
        """Last observed state per point in frame order: 1 occupied, 0 free, -1 never.

        A spot a person stood in and later left ends ``free``; a placed
        object seen until the end of the walk ends ``occupied``.
        """
        state = np.full(len(points_m), -1, dtype=np.int8)
        band = np.full(len(points_m), tolerance_m)
        for frame, buffer in zip(self._frames, self._buffers, strict=True):
            is_free, is_occupied = self._classify(frame, buffer, points_m, band)
            state[is_free] = 0
            state[is_occupied] = 1
        return state

    def _pool(
        self, frame: CameraFrame, depth_m: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Nearest valid return per buffer cell; cells with no return are unknown."""
        if depth_m.shape != (frame.camera.height, frame.camera.width):
            raise ValueError(
                f"frame {frame.frame_id}: depth raster {depth_m.shape} does not match "
                f"intrinsics {frame.camera.height}x{frame.camera.width}"
            )
        _, width, height = self._scale(frame)
        block = max(1, frame.camera.width // width)
        rows, cols = height * block, width * block
        cropped = np.where(depth_m > 0, depth_m, np.inf)[:rows, :cols]
        padded = np.full((rows, cols), np.inf)
        padded[: cropped.shape[0], : cropped.shape[1]] = cropped
        return padded.reshape(height, block, width, block).min(axis=(1, 3))

    def query(
        self, points_m: NDArray[np.float64], *, tolerance_m: NDArray[np.float64]
    ) -> Visibility:
        """Classify (N, 3) points against every sampled frame.

        ``tolerance_m`` (N,) is the depth band around each point counted as
        the same surface: sensor noise plus the object's own half extent.
        """
        free: list[list[FrameId]] = [[] for _ in range(len(points_m))]
        occupied: list[list[FrameId]] = [[] for _ in range(len(points_m))]
        for frame, buffer in zip(self._frames, self._buffers, strict=True):
            is_free, is_occupied = self._classify(frame, buffer, points_m, tolerance_m)
            for index in np.flatnonzero(is_free):
                free[index].append(frame.frame_id)
            for index in np.flatnonzero(is_occupied):
                occupied[index].append(frame.frame_id)
        return Visibility(
            free=tuple(tuple(ids) for ids in free),
            occupied=tuple(tuple(ids) for ids in occupied),
        )

    def counts(
        self, points_m: NDArray[np.float64], *, tolerance_m: float
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Numbers of frames seeing through / onto each point, for bulk voxel queries."""
        free = np.zeros(len(points_m), dtype=np.int64)
        occupied = np.zeros(len(points_m), dtype=np.int64)
        band = np.full(len(points_m), tolerance_m)
        for frame, buffer in zip(self._frames, self._buffers, strict=True):
            is_free, is_occupied = self._classify(frame, buffer, points_m, band)
            free += is_free
            occupied += is_occupied
        return free, occupied

    def _classify(
        self,
        frame: CameraFrame,
        buffer: NDArray[np.float64],
        points_m: NDArray[np.float64],
        tolerance_m: NDArray[np.float64],
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        u, v, depth, inside = self._project(
            frame, points_m, max_depth_m=self._max_range_m
        )
        surface = np.full(len(points_m), np.inf)
        surface[inside] = buffer[v[inside], u[inside]]
        known = inside & np.isfinite(surface)
        return (
            known & (surface > depth + tolerance_m),
            known & (np.abs(surface - depth) <= tolerance_m),
        )

    def _scale(self, frame: CameraFrame) -> tuple[float, int, int]:
        scale = _BUFFER_WIDTH_PX / frame.camera.width
        return scale, _BUFFER_WIDTH_PX, max(1, round(frame.camera.height * scale))

    def _project(
        self, frame: CameraFrame, points_m: NDArray[np.float64], *, max_depth_m: float
    ) -> tuple[
        NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]
    ]:
        world_to_camera = np.linalg.inv(frame.camera_to_world)
        camera = points_m @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        depth = camera[:, 2]
        scale, width, height = self._scale(frame)
        k = frame.camera
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor((camera[:, 0] / depth * k.fx + k.cx) * scale)
            v = np.floor((camera[:, 1] / depth * k.fy + k.cy) * scale)
        inside = (
            (depth > _MIN_DEPTH_M)
            & (depth < max_depth_m)
            & (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )
        u = np.where(inside, u, 0).astype(np.int64)
        v = np.where(inside, v, 0).astype(np.int64)
        return u, v, depth, inside

    def _render(
        self, frame: CameraFrame, cloud_m: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        _, width, height = self._scale(frame)
        # Splat far surfaces too, so a far wall behind a query point still
        # proves the camera saw through it.
        u, v, depth, inside = self._project(frame, cloud_m, max_depth_m=_RENDER_DEPTH_M)
        buffer = np.full((height, width), np.inf)
        np.minimum.at(buffer, (v[inside], u[inside]), depth[inside])
        # Fill isolated holes from neighbours without eroding measured pixels.
        filled = minimum_filter(buffer, size=3, mode="nearest")
        return np.where(np.isfinite(buffer), buffer, filled)
