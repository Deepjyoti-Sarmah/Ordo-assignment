"""Object Instance inventory from detections on RGB frames with paired depth.

Coordinates: detections arrive in source RGB pixels (u right, v down, the
recorded 1920×1440 sensor raster, not the upright display orientation).
Positions are native capture-world metres from ``ordo.projection``; the
ARKit-derived world is gravity aligned with +Y up. No alignment, scale
correction or pose refinement is applied.

RGB/depth pairing is owned by ``ordo.pairing``; callers pass paired frames.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from ordo.capture import CameraToWorld, DepthObservation, FrameId
from ordo.projection import project_depth_to_world

type Vector3 = tuple[float, float, float]
type BoxXYXY = tuple[float, float, float, float]
"""Pixel box (left, top, right, bottom); continuous edges, right/bottom exclusive."""
type QuarterTurns = Literal[0, 1, 2, 3]
"""Counter-clockwise quarter turns, as ``numpy.rot90(image, k)``."""

PERSON_LABEL = "person"


@dataclass(frozen=True, slots=True, kw_only=True)
class Detection:
    """One detector hypothesis in the image the detector was given.

    ``mask`` is a boolean raster of that image's shape, or None for box-only
    detectors. The caller owns the array and must not mutate it.
    """

    label: str
    score: float
    box_px: BoxXYXY
    mask: NDArray[np.bool_] | None


@dataclass(frozen=True, slots=True, kw_only=True)
class DetectorInfo:
    name: str
    version: str
    weights: str
    weights_sha256: str
    settings: dict[str, float | int | str]


class Detector(Protocol):
    """Detection seam: unit tests substitute a fake, the CLI uses YOLO."""

    def describe(self) -> DetectorInfo: ...

    def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
        """Detect on an upright (H, W, 3) uint8 RGB image; coordinates in that image."""
        ...


def suppress_same_object_duplicates(
    detections: Sequence[Detection], *, containment: float = 0.8
) -> list[Detection]:
    """Drop a same-label detection mostly contained in a higher-scoring one.

    Detectors sometimes emit both an object and a box/mask spanning it plus a
    neighbour. Containment is measured on masks (boxes if absent) relative to
    the smaller region, so adjacent objects (books on a shelf) are kept.
    """
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda d: d.score, reverse=True):
        if not any(
            other.label == detection.label
            and _containment(detection, other) >= containment
            for other in kept
        ):
            kept.append(detection)
    return kept


def _containment(a: Detection, b: Detection) -> float:
    if a.mask is not None and b.mask is not None and a.mask.shape == b.mask.shape:
        overlap = int(np.count_nonzero(a.mask & b.mask))
        smaller = min(int(np.count_nonzero(a.mask)), int(np.count_nonzero(b.mask)))
    else:
        left = max(a.box_px[0], b.box_px[0])
        top = max(a.box_px[1], b.box_px[1])
        right = min(a.box_px[2], b.box_px[2])
        bottom = min(a.box_px[3], b.box_px[3])
        overlap = max(0.0, right - left) * max(0.0, bottom - top)
        smaller = min(_box_area(a.box_px), _box_area(b.box_px))
    return overlap / smaller if smaller > 0 else 0.0


def _box_area(box: BoxXYXY) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


class WithPersonDetector:
    """Union of a primary detector with a second detector's people.

    Open-vocabulary models miss people that a COCO model finds; blurring
    must not depend on the primary vocabulary. Only ``person`` detections
    are taken from ``people``.
    """

    def __init__(self, primary: Detector, people: Detector) -> None:
        self._primary = primary
        self._people = people

    def describe(self) -> DetectorInfo:
        a, b = self._primary.describe(), self._people.describe()
        return DetectorInfo(
            name=f"{a.name} + people from {b.name}",
            version=a.version,
            weights=f"{a.weights} + {b.weights}",
            weights_sha256=a.weights_sha256,
            settings={
                **a.settings,
                "person_weights": b.weights,
                "person_weights_sha256": b.weights_sha256,
            },
        )

    def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
        people = [d for d in self._people.detect(image_rgb) if d.label == PERSON_LABEL]
        return [*self._primary.detect(image_rgb), *people]


def upright_quarter_turns(
    camera_to_world: CameraToWorld, *, world_up: Vector3 = (0.0, 1.0, 0.0)
) -> QuarterTurns:
    """Quarter turns that put ``world_up`` (ARKit: +Y) towards the image top.

    Detectors trained on upright photos miss most objects in the sideways
    sensor raster of a portrait-held phone.
    """
    rotation = np.asarray(camera_to_world.rotation)
    up_x, up_y = (rotation.T @ np.asarray(world_up))[:2]
    if abs(up_y) >= abs(up_x):
        return 0 if up_y <= 0 else 2
    return 3 if up_x < 0 else 1


def rotate_box(
    box: BoxXYXY, quarter_turns: QuarterTurns, *, size_wh: tuple[int, int]
) -> BoxXYXY:
    """Map a box through ``numpy.rot90(image, quarter_turns)`` of an image of ``size_wh``.

    The inverse of turn k on size (w, h) is turn (4 - k) % 4 on the rotated size.
    """
    width, height = size_wh
    left, top, right, bottom = box
    corners = [(left, top), (right, bottom)]
    match quarter_turns:
        case 0:
            mapped = corners
        case 1:
            mapped = [(y, width - x) for x, y in corners]
        case 2:
            mapped = [(width - x, height - y) for x, y in corners]
        case 3:
            mapped = [(height - y, x) for x, y in corners]
    xs, ys = [x for x, _ in mapped], [y for _, y in mapped]
    return (min(xs), min(ys), max(xs), max(ys))


def rotated_size(
    size_wh: tuple[int, int], quarter_turns: QuarterTurns
) -> tuple[int, int]:
    width, height = size_wh
    return (height, width) if quarter_turns % 2 else (width, height)


_INVERSE_TURNS: dict[QuarterTurns, QuarterTurns] = {0: 0, 1: 3, 2: 2, 3: 1}


def detect_in_source_frame(
    detector: Detector, image_rgb: NDArray[np.uint8], quarter_turns: QuarterTurns
) -> list[Detection]:
    """Detect on the upright view and return detections in source raster pixels."""
    height, width = image_rgb.shape[:2]
    upright = np.ascontiguousarray(np.rot90(image_rgb, quarter_turns))
    inverse = _INVERSE_TURNS[quarter_turns]
    up_size = rotated_size((width, height), quarter_turns)
    result: list[Detection] = []
    for detection in detector.detect(upright):
        mask = None
        if detection.mask is not None:
            mask = np.ascontiguousarray(np.rot90(detection.mask, inverse))
            mask.setflags(write=False)
        result.append(
            replace(
                detection,
                box_px=rotate_box(detection.box_px, inverse, size_wh=up_size),
                mask=mask,
            )
        )
    return result


@dataclass(frozen=True, slots=True, kw_only=True)
class Localization:
    """Robust world-metre summary of one detection's depth support."""

    centroid_m: Vector3
    aabb_min_m: Vector3
    aabb_max_m: Vector3
    point_count: int
    median_depth_m: float


def localize_detection(
    detection: Detection,
    observation: DepthObservation,
    *,
    rgb_size_wh: tuple[int, int],
    max_depth_m: float,
    min_points: int,
) -> Localization | None:
    """Back-project the detection's depth pixels; None if support is too weak.

    Each depth pixel (u, v) samples RGB pixel (u / sx, v / sy) with
    sx = depth_width / rgb_width, the same integer-indexed scaling that
    ``read_capture`` applies to the calibration. The depth-domain mask is
    eroded by one pixel against edge bleed, and depths farther than
    3 scaled MADs (at least 10 cm) from the median are dropped so background
    seen through or beside the object does not drag the centroid.
    The centroid is the per-axis median; the AABB spans the 5th to 95th
    percentiles.
    """
    depth_h, depth_w = (
        int(observation.depth_m.shape[0]),
        int(observation.depth_m.shape[1]),
    )
    rgb_w, rgb_h = rgb_size_wh
    rows = np.clip(np.rint(np.arange(depth_h) * rgb_h / depth_h), 0, rgb_h - 1)
    cols = np.clip(np.rint(np.arange(depth_w) * rgb_w / depth_w), 0, rgb_w - 1)
    if detection.mask is not None:
        support = detection.mask[np.ix_(rows.astype(np.intp), cols.astype(np.intp))]
    else:
        left, top, right, bottom = detection.box_px
        support = np.outer(
            (rows >= top) & (rows < bottom), (cols >= left) & (cols < right)
        )
    eroded = _erode(support)
    if np.count_nonzero(eroded) >= min_points:
        support = eroded
    depth = np.where(support, observation.depth_m, 0.0)
    depth[depth > max_depth_m] = 0.0
    valid = depth[depth > 0]
    if valid.size < min_points:
        return None
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median))) * 1.4826
    band = max(0.10, 3.0 * mad)
    depth[np.abs(depth - median) > band] = 0.0
    if np.count_nonzero(depth) < min_points:
        return None
    depth.setflags(write=False)
    points = project_depth_to_world(replace(observation, depth_m=depth))
    centroid = np.median(points, axis=0)
    low, high = np.percentile(points, [5, 95], axis=0)
    return Localization(
        centroid_m=_vec(centroid),
        aabb_min_m=_vec(low),
        aabb_max_m=_vec(high),
        point_count=len(points),
        median_depth_m=median,
    )


def _erode(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    padded = np.pad(mask, 1, constant_values=False)
    result = padded[1:-1, 1:-1].copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        result &= padded[
            1 + dy : padded.shape[0] - 1 + dy, 1 + dx : padded.shape[1] - 1 + dx
        ]
    return result


def _vec(values: NDArray[np.float64]) -> Vector3:
    return (float(values[0]), float(values[1]), float(values[2]))


@dataclass(frozen=True, slots=True, kw_only=True)
class Sighting:
    """A localized detection in one paired frame."""

    frame_id: FrameId
    label: str
    score: float
    box_px: BoxXYXY
    mask_area_px: int
    localization: Localization


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectInstance:
    """Sightings of one physical object; at most one sighting per frame."""

    label: str
    sightings: tuple[Sighting, ...]

    @property
    def centroid_m(self) -> Vector3:
        return _vec(
            np.median([s.localization.centroid_m for s in self.sightings], axis=0)
        )

    @property
    def aabb_m(self) -> tuple[Vector3, Vector3]:
        """Median of per-view box bounds: one partial view cannot dominate."""
        low = np.median([s.localization.aabb_min_m for s in self.sightings], axis=0)
        high = np.median([s.localization.aabb_max_m for s in self.sightings], axis=0)
        return _vec(low), _vec(high)

    @property
    def frame_ids(self) -> tuple[FrameId, ...]:
        return tuple(sorted(s.frame_id for s in self.sightings))

    @property
    def spread_m(self) -> float:
        """Largest distance from a view's centroid to the instance centroid."""
        centre = np.asarray(self.centroid_m)
        return max(
            float(np.linalg.norm(np.asarray(s.localization.centroid_m) - centre))
            for s in self.sightings
        )

    @property
    def confidence(self) -> float:
        return float(np.mean([s.score for s in self.sightings]))

    def best_sighting(self) -> Sighting:
        """Highest score, ties broken by larger mask and then frame ID."""
        return max(self.sightings, key=lambda s: (s.score, s.mask_area_px, s.frame_id))


def associate_sightings(
    sightings: Iterable[Sighting], *, merge_distance_m: float
) -> list[ObjectInstance]:
    """Group same-label sightings into Object Instances by 3D proximity.

    Greedy centroid-linkage agglomeration: repeatedly merge the closest pair
    of same-label groups whose median centroids are within
    ``merge_distance_m``, never merging groups that share a frame. Two
    same-label detections in one frame are two objects, which keeps
    neighbouring chairs separate even when their centroids are close.
    Output order is by first frame ID, then label.
    """
    groups: list[list[Sighting]] = [[s] for s in sightings]
    centroids: list[NDArray[np.float64]] = [
        np.asarray(g[0].localization.centroid_m) for g in groups
    ]
    while True:
        best: tuple[float, int, int] | None = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if groups[i][0].label != groups[j][0].label:
                    continue
                distance = float(np.linalg.norm(centroids[i] - centroids[j]))
                if distance > merge_distance_m or (
                    best is not None and distance >= best[0]
                ):
                    continue
                if {s.frame_id for s in groups[i]} & {s.frame_id for s in groups[j]}:
                    continue
                best = (distance, i, j)
        if best is None:
            break
        _, i, j = best
        groups[i].extend(groups.pop(j))
        centroids.pop(j)
        centroids[i] = np.median([s.localization.centroid_m for s in groups[i]], axis=0)
    instances = [
        ObjectInstance(
            label=g[0].label, sightings=tuple(sorted(g, key=lambda s: s.frame_id))
        )
        for g in groups
    ]
    return sorted(instances, key=lambda o: (o.frame_ids[0], o.label, o.centroid_m))


class PlacedInstance(Protocol):
    """What duplicate checks read from an instance or a merged shelving run."""

    @property
    def label(self) -> str: ...

    @property
    def centroid_m(self) -> Vector3: ...

    @property
    def frame_ids(self) -> tuple[FrameId, ...]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class DuplicateSuspect:
    first: int
    second: int
    distance_m: float
    co_visible: bool


def suspected_duplicates(
    instances: Sequence[PlacedInstance], *, within_m: float
) -> list[DuplicateSuspect]:
    """Same-label instance pairs closer than ``within_m`` for human review.

    ``co_visible`` pairs were detected together in at least one frame, which
    is evidence of two objects; the others may be one object split by
    localization error.
    """
    suspects: list[DuplicateSuspect] = []
    for i, first in enumerate(instances):
        for j in range(i + 1, len(instances)):
            second = instances[j]
            if first.label != second.label:
                continue
            distance = math.dist(first.centroid_m, second.centroid_m)
            if distance <= within_m:
                suspects.append(
                    DuplicateSuspect(
                        first=i,
                        second=j,
                        distance_m=distance,
                        co_visible=bool(set(first.frame_ids) & set(second.frame_ids)),
                    )
                )
    return suspects
