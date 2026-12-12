"""RGB↔depth pairing rule for Stray Scanner exports and its image-based check.

Rule: encoded video sample k, in presentation order with the MP4 edit list
ignored, pairs with source frame ID k (the decimal value of the six-digit
depth/odometry ID). Source basis: the app's dataset encoder writes one video
sample and the depth/confidence/odometry records for the same saved ARFrame in
one call, and ARKit's sceneDepth is registered to that frame's capturedImage.

Source reading alone does not establish the rule for a given file, so every
run measures it: for sampled frames, correlate depth-edge strength with
RGB-edge strength at temporal offsets around zero. A correct pairing should
peak at offset 0 in most frames. The check tests the temporal ordinal only;
spatial registration still relies on ARKit's shared field of view.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ordo.capture import FrameId

RULE = (
    "encoded video sample k (presentation order, MP4 edit list ignored) "
    "pairs with source frame ID k"
)
OFFSETS = (-3, -2, -1, 0, 1, 2, 3)
_MIN_CHECKED_FRAMES = 10
_MIN_WIN_FRACTION = 0.7

type PairingStatus = Literal[
    "verified_by_image_check", "contradicted_by_image_check", "assumed", "unavailable"
]


@dataclass(frozen=True, slots=True, kw_only=True)
class PairingCheck:
    """Outcome of the temporal-offset check; correlations are Pearson r means."""

    status: PairingStatus
    checked_frames: int
    mean_edge_correlation_by_offset: dict[int, float]
    wins_by_offset: dict[int, int]
    reason: str


def sample_for_frame(frame_id: FrameId, *, sample_count: int) -> int | None:
    """Return the paired video sample ordinal, or None when the video has none."""
    k = int(frame_id)
    return k if k < sample_count else None


def score_offsets(
    depth_m: NDArray[np.float64], rgb_by_offset: Sequence[NDArray[np.uint8]]
) -> tuple[float, ...] | None:
    """Edge correlation of one depth raster with the RGB samples at OFFSETS.

    `rgb_by_offset[i]` is the (rows, cols, 3) sample at frame k + OFFSETS[i],
    already resized to the depth raster. Returns None when an image or the
    depth is flat (correlation undefined). Pure; inputs are not mutated.
    """
    if len(rgb_by_offset) != len(OFFSETS):
        raise ValueError(f"expected {len(OFFSETS)} RGB samples")
    for rgb in rgb_by_offset:
        if rgb.shape[:2] != depth_m.shape:
            raise ValueError(f"RGB raster {rgb.shape[:2]} != depth {depth_m.shape}")
    # Log depth makes a discontinuity score similarly near and far.
    depth_edges = _edges(np.log(np.maximum(depth_m, 1e-3)))
    image_edges = [_edges(rgb.mean(axis=2)) for rgb in rgb_by_offset]
    if not depth_edges.std() > 0 or not all(e.std() > 0 for e in image_edges):
        return None
    return tuple(float(np.corrcoef(depth_edges, e)[0, 1]) for e in image_edges)


def judge_pairing(frame_scores: Sequence[tuple[float, ...]]) -> PairingCheck:
    """Decide the rule's status from per-frame `score_offsets` results."""
    scores = {o: [s[i] for s in frame_scores] for i, o in enumerate(OFFSETS)}
    checked = len(scores[0])
    means = {o: float(np.mean(v)) if v else 0.0 for o, v in scores.items()}
    wins = {o: 0 for o in OFFSETS}
    if checked:
        table = np.array([scores[o] for o in OFFSETS])
        for index in table.argmax(axis=0):
            wins[OFFSETS[int(index)]] += 1
    if checked < _MIN_CHECKED_FRAMES:
        return PairingCheck(
            status="assumed",
            checked_frames=checked,
            mean_edge_correlation_by_offset=means,
            wins_by_offset=wins,
            reason=f"only {checked} frames could be checked (< {_MIN_CHECKED_FRAMES})",
        )
    best = max(OFFSETS, key=lambda o: means[o])
    if best == 0 and wins[0] >= _MIN_WIN_FRACTION * checked:
        return PairingCheck(
            status="verified_by_image_check",
            checked_frames=checked,
            mean_edge_correlation_by_offset=means,
            wins_by_offset=wins,
            reason=(
                f"offset 0 has the highest mean edge correlation and wins "
                f"{wins[0]}/{checked} frames (threshold {_MIN_WIN_FRACTION:.0%})"
            ),
        )
    if best != 0:
        return PairingCheck(
            status="contradicted_by_image_check",
            checked_frames=checked,
            mean_edge_correlation_by_offset=means,
            wins_by_offset=wins,
            reason=f"offset {best} correlates better than offset 0",
        )
    return PairingCheck(
        status="assumed",
        checked_frames=checked,
        mean_edge_correlation_by_offset=means,
        wins_by_offset=wins,
        reason=f"offset 0 wins only {wins[0]}/{checked} frames",
    )


def _edges(image: NDArray[np.float64]) -> NDArray[np.float64]:
    gy, gx = np.gradient(image)
    return np.hypot(gx, gy).ravel()
