"""Sample frames from a worn-camera walk video and split side-by-side stereo.

A walk video is either `mono` (one view per frame) or `sbs` (left and right
views packed side by side in one frame, left view in the left half). Each
sampled frame keeps its decode ordinal in the source video (`frame_index`)
and its presentation time (`timestamp_s`, edit list ignored), so every image
written here can be traced back to one encoded sample.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from ordo.video import VideoError, iter_rgb, probe_video

type Layout = Literal["mono", "sbs"]
type ViewName = Literal["mono", "left", "right"]

# Row agreement is judged on the spread of row offsets, not their median: a
# stereo mount may sit a few pixels vertically offset (measured: GS ~6 px, RS
# ~20 px at 480 px), which is a constant shift, while a wrong split or a
# temporal mismatch scatters the rows.
_SPLIT_CHECK_MAX_DY_IQR_FRACTION = 0.02
_SPLIT_CHECK_MAX_ABS_DY_FRACTION = 0.1
_SPLIT_CHECK_MIN_MATCHES = 20


@dataclass(frozen=True, slots=True, kw_only=True)
class SampledFrame:
    """One sampled source frame; `images` maps view name to an image path."""

    frame_index: int
    timestamp_s: float
    requested_s: float
    images: tuple[tuple[ViewName, Path], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class StereoSplitCheck:
    """Feature agreement between the two halves of one SBS frame.

    `dy` is left row minus right row and `disparity` left column minus right
    column for cross-checked ORB matches within 10% of the height in row.
    `consistent` means rows agree up to a constant offset (row IQR ≤ 2% of
    height, |median dy| ≤ 10%) and disparities spread (IQR ≥ 0.5 px), as
    real parallax does and one image shifted against itself does not.
    Disparity sign alone cannot prove which half is left for unrectified
    fisheye views (a toed-in mount shifts every disparity); the SfM baseline
    direction is the authoritative test, so the sign is only reported.
    """

    frame_index: int
    matches: int
    median_dy_px: float
    dy_iqr_px: float
    median_disparity_px: float
    disparity_iqr_px: float
    positive_disparity_fraction: float
    consistent: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class WalkFrames:
    """Sampled frames of one walk, in source order."""

    video: Path
    layout: Layout
    rate_hz: float
    source_size_px: tuple[int, int]
    view_size_px: tuple[int, int]
    source_frames: int
    frames: tuple[SampledFrame, ...]
    split_checks: tuple[StereoSplitCheck, ...]


def views_for(layout: Layout) -> tuple[ViewName, ...]:
    """View names produced by a layout, in output order."""
    return ("mono",) if layout == "mono" else ("left", "right")


def split_views(
    frame: NDArray[np.uint8], *, layout: Layout
) -> tuple[NDArray[np.uint8], ...]:
    """Return the views of one decoded (H, W, 3) frame, borrowing its memory.

    `sbs` requires an even width and returns (left half, right half).
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) frame, got {frame.shape}")
    if layout == "mono":
        return (frame,)
    width = frame.shape[1]
    if width % 2:
        raise ValueError(f"side-by-side frame width {width} is odd")
    half = width // 2
    return (frame[:, :half], frame[:, half:])


def check_stereo_split(
    left: NDArray[np.uint8], right: NDArray[np.uint8], *, frame_index: int
) -> StereoSplitCheck:
    """Match ORB features between halves and test row agreement and disparity sign.

    Matched rows must agree up to a constant mount offset; see StereoSplitCheck.
    """
    orb = cv2.ORB.create(nfeatures=2000)
    grey_left = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    grey_right = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    kp_left, desc_left = orb.detectAndCompute(grey_left, None)
    kp_right, desc_right = orb.detectAndCompute(grey_right, None)
    # OpenCV returns no descriptors (None at runtime) when no keypoint is found.
    if not kp_left or not kp_right:
        return _failed_check(frame_index)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(desc_left, desc_right)
    if len(matches) < _SPLIT_CHECK_MIN_MATCHES:
        return _failed_check(frame_index)
    pl = np.array([kp_left[m.queryIdx].pt for m in matches], dtype=np.float64)
    pr = np.array([kp_right[m.trainIdx].pt for m in matches], dtype=np.float64)
    dy = pl[:, 1] - pr[:, 1]
    height = left.shape[0]
    near = np.abs(dy) <= _SPLIT_CHECK_MAX_ABS_DY_FRACTION * height
    if np.count_nonzero(near) < _SPLIT_CHECK_MIN_MATCHES:
        return _failed_check(frame_index, matches=len(matches))
    dy = dy[near]
    disparity = (pl[:, 0] - pr[:, 0])[near]
    dy_iqr, disparity_iqr = _iqr(dy), _iqr(disparity)
    return StereoSplitCheck(
        frame_index=frame_index,
        matches=len(matches),
        median_dy_px=float(np.median(dy)),
        dy_iqr_px=dy_iqr,
        median_disparity_px=float(np.median(disparity)),
        disparity_iqr_px=disparity_iqr,
        positive_disparity_fraction=float(np.mean(disparity > 0)),
        consistent=dy_iqr <= _SPLIT_CHECK_MAX_DY_IQR_FRACTION * height
        and disparity_iqr >= 0.5,
    )


def sample_times(pts_s: Sequence[float], *, rate_hz: float) -> list[tuple[int, float]]:
    """Pick (ordinal, requested time) per tick of `rate_hz` from sorted PTS.

    Each tick k requests t0 + k / rate_hz and takes the first sample at or
    after it (with 1 ms tolerance), so no sample is chosen twice and no
    sample's time is altered.
    """
    if not rate_hz > 0:
        raise ValueError("sample rate must be positive")
    if not pts_s:
        return []
    start = pts_s[0]
    chosen: list[tuple[int, float]] = []
    tick, ordinal = 0, 0
    while ordinal < len(pts_s):
        requested = start + tick / rate_hz
        while ordinal < len(pts_s) and pts_s[ordinal] < requested - 1e-3:
            ordinal += 1
        if ordinal == len(pts_s):
            break
        chosen.append((ordinal, requested))
        ordinal += 1
        tick += 1
        # Skip ticks already passed by a sparse stream.
        while start + tick / rate_hz < pts_s[ordinal - 1] - 1e-3:
            tick += 1
    return chosen


def extract_walk_frames(
    video: Path,
    *,
    layout: Layout,
    rate_hz: float,
    image_dirs: dict[ViewName, Path],
    check_every: int = 10,
    max_frames: int | None = None,
) -> WalkFrames:
    """Decode `video` once and write sampled views as JPEG into `image_dirs`.

    Files are named `f{frame_index:06d}.jpg` in each view directory, so the
    left and right images of one frame share a name. Every `check_every`-th
    SBS sample is split-checked. Raises VideoError for unreadable video and
    ValueError for a missing view directory or an invalid layout.
    """
    views = views_for(layout)
    if set(image_dirs) != set(views):
        raise ValueError(f"layout {layout} needs image dirs for {views}")
    stream = probe_video(video)
    wanted = dict(sample_times(stream.sample_pts_s, rate_hz=rate_hz))
    if max_frames is not None:
        wanted = dict(sorted(wanted.items())[:max_frames])
    for directory in image_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    frames: list[SampledFrame] = []
    checks: list[StereoSplitCheck] = []
    decoded = 0
    view_size = (0, 0)
    for ordinal, rgb in enumerate(
        iter_rgb(video, width=stream.width, height=stream.height)
    ):
        decoded += 1
        if ordinal not in wanted:
            continue
        parts = split_views(rgb, layout=layout)
        view_size = (parts[0].shape[1], parts[0].shape[0])
        written: list[tuple[ViewName, Path]] = []
        for name, image in zip(views, parts, strict=True):
            path = image_dirs[name] / f"f{ordinal:06d}.jpg"
            if not cv2.imwrite(
                str(path),
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            ):
                raise OSError(f"{path}: cannot write frame {ordinal}")
            written.append((name, path))
        if layout == "sbs" and len(frames) % check_every == 0:
            checks.append(check_stereo_split(parts[0], parts[1], frame_index=ordinal))
        frames.append(
            SampledFrame(
                frame_index=ordinal,
                timestamp_s=stream.sample_pts_s[ordinal],
                requested_s=wanted[ordinal],
                images=tuple(written),
            )
        )
    if decoded != len(stream.sample_pts_s):
        raise VideoError(
            f"{video}: decoded {decoded} frames but the container lists "
            f"{len(stream.sample_pts_s)} samples"
        )
    return WalkFrames(
        video=video,
        layout=layout,
        rate_hz=rate_hz,
        source_size_px=(stream.width, stream.height),
        view_size_px=view_size,
        source_frames=decoded,
        frames=tuple(frames),
        split_checks=tuple(checks),
    )


def _failed_check(frame_index: int, *, matches: int = 0) -> StereoSplitCheck:
    return StereoSplitCheck(
        frame_index=frame_index,
        matches=matches,
        median_dy_px=float("nan"),
        dy_iqr_px=float("nan"),
        median_disparity_px=float("nan"),
        disparity_iqr_px=float("nan"),
        positive_disparity_fraction=float("nan"),
        consistent=False,
    )


def _iqr(values: NDArray[np.float64]) -> float:
    q1, q3 = np.percentile(values, [25, 75])
    return float(q3 - q1)
