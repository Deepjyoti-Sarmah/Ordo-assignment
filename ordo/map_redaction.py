"""Blur people in the RGB that colours `ordo map`'s fused cloud.

The map decodes RGB at depth resolution, which is too coarse to find people.
`redact_kept_frames` therefore decodes the fused frames again at full
resolution, asks a person masker for each, and blurs the masked pixels of the
depth-resolution copy before any colour reaches the voxel accumulator.
Geometry is untouched: only colours change.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from ordo.capture import FrameId
from ordo.ledger import JsonValue, RgbSample
from ordo.objects import Detector
from ordo.video import VideoStream, iter_rgb

PERSON_LABEL = "person"
# Box padding and blur strength match `ordo objects` evidence redaction.
_BOX_PAD = 0.1
_BLUR_FRACTION = 1 / 40
_MIN_SIGMA_PX = 3.0


@dataclass(frozen=True, slots=True)
class PersonMasker:
    """Full-resolution RGB in, boolean person mask of the same height/width out."""

    name: str
    mask: Callable[[NDArray[np.uint8]], NDArray[np.bool_]]


def detector_person_masker(detector: Detector, *, min_score: float) -> PersonMasker:
    """Union of padded person boxes and segmentation masks at or above `min_score`."""

    def mask(image: NDArray[np.uint8]) -> NDArray[np.bool_]:
        height, width = image.shape[:2]
        canvas = np.zeros((height, width), dtype=bool)
        for d in detector.detect(image):
            if d.label != PERSON_LABEL or d.score < min_score:
                continue
            left, top, right, bottom = d.box_px
            pad_x, pad_y = _BOX_PAD * (right - left), _BOX_PAD * (bottom - top)
            canvas[
                max(0, int(top - pad_y)) : int(bottom + pad_y) + 1,
                max(0, int(left - pad_x)) : int(right + pad_x) + 1,
            ] = True
            if d.mask is not None:
                canvas |= d.mask
        return canvas

    info = detector.describe()
    return PersonMasker(name=f"{info.name} {info.version} ({info.weights})", mask=mask)


def blur_masked(
    rgb: NDArray[np.uint8], full_mask: NDArray[np.bool_]
) -> tuple[NDArray[np.uint8], int]:
    """Blur `rgb` wherever any part of its pixel footprint is masked.

    `full_mask` may be larger than `rgb` (same field of view); a low-resolution
    pixel counts as masked if any full-resolution pixel under it is. Returns a
    new array and the number of blurred pixels.
    """
    height, width = rgb.shape[:2]
    coverage = cv2.resize(
        full_mask.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA
    )
    masked = coverage > 0
    count = int(np.count_nonzero(masked))
    if count == 0:
        return rgb.copy(), 0
    # Floor the strength so small rasters (or a tiny depth map) still lose detail.
    sigma = max(_MIN_SIGMA_PX, max(height, width) * _BLUR_FRACTION)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = rgb.copy()
    out[masked] = blurred[masked]
    return out, count


def redact_kept_frames(
    video: VideoStream,
    kept: dict[FrameId, NDArray[np.uint8]],
    samples: dict[FrameId, RgbSample],
    masker: PersonMasker,
) -> dict[str, JsonValue]:
    """Replace each kept depth-resolution frame with its person-blurred copy.

    Mutates `kept` in place (the caller owns it and has not used it yet).
    Returns counts for the map report.
    """
    by_ordinal = {s.ordinal: f for f, s in samples.items() if f in kept}
    frames_checked = frames_with_people = pixels = 0
    for ordinal, full in enumerate(
        iter_rgb(video.path, width=video.width, height=video.height)
    ):
        frame_id = by_ordinal.get(ordinal)
        if frame_id is None:
            continue
        frames_checked += 1
        kept[frame_id], blurred = blur_masked(kept[frame_id], masker.mask(full))
        if blurred:
            frames_with_people += 1
            pixels += blurred
    return {
        "person_blur": "applied",
        "detector": masker.name,
        "frames_checked": frames_checked,
        "frames_missing_from_video": len(kept) - frames_checked,
        "frames_with_people": frames_with_people,
        "depth_resolution_pixels_blurred": pixels,
        "scope": "colours of fused points only; geometry is unchanged",
    }
