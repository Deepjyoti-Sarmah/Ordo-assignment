"""`ordo objects`: a local, redacted Object Instance inventory for one Capture.

Writes into a new or empty output directory:

- ``inventory.json``: a scene-v1 manifest (dataset/schema) whose ``objects``
  are supported instances with world-metre centroid/AABB and per-frame
  evidence; ``inventory`` records pairing, detector, thresholds, rejected
  candidates and suspected duplicates.
- ``report.json``: counts, runtime and host.
- ``frames/frame-NNNNNN.jpg`` and ``crops/<id>.jpg``: upright, downscaled,
  person-blurred derivatives, marked ``pending_human_review``.
- ``context.ply`` (optional): a sparse coloured cloud of the sampled frames.

People are blurred in memory before any image is encoded or written.
"""

import hashlib
import io
import json
import math
import os
import platform
import re
import time
import warnings
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

from ordo.capture import DepthObservation, FrameId, index_capture, read_observation
from ordo.objects import (
    PERSON_LABEL,
    BoxXYXY,
    Detection,
    Detector,
    Localization,
    ObjectInstance,
    QuarterTurns,
    Sighting,
    Vector3,
    associate_sightings,
    detect_in_source_frame,
    localize_detection,
    rotate_box,
    suppress_same_object_duplicates,
    suspected_duplicates,
    upright_quarter_turns,
)
from ordo.pairing import OFFSETS, judge_pairing, sample_for_frame, score_offsets
from ordo.pairing import RULE as PAIRING_RULE
from ordo.projection import project_depth_to_world
from ordo.walk_source import (
    VisiblePoints,
    Walk,
    localize_from_points,
    visible_points,
)

EVIDENCE_LONG_SIDE_PX = 960
REVIEW_PENDING = "pending_human_review"
_PAIRING_CHECK_EVERY = 3  # frame IDs between pairing-check samples
_STRUCTURAL_LABELS = frozenset({"shelf section", "shelf", "fridge/freezer", "fridge"})
_SHELVING_GAP_M = 0.25
_NOMINAL_SIGHTING_MERGE_M = 0.5

type _UpAxis = Literal["y", "z"]
type _Bounds = tuple[Vector3, Vector3]


@dataclass(frozen=True, slots=True, kw_only=True)
class InventorySettings:
    """Thresholds recorded verbatim in the inventory; all distances in metres."""

    stride: int = 5
    min_score: float = 0.4
    person_score: float = 0.1
    merge_distance_m: float = _NOMINAL_SIGHTING_MERGE_M
    min_views: int = 2
    max_depth_m: float = 5.0
    min_points: int = 20
    write_cloud: bool = True


@dataclass(frozen=True, slots=True, kw_only=True)
class InventoryResult:
    supported: int
    unsupported: int
    per_class: dict[str, int]


@dataclass(frozen=True, slots=True, kw_only=True)
class _FrameRecord:
    frame_id: FrameId
    decoded_index: int
    pts_s: float | None
    timestamp_s: float | None
    quarter_turns: QuarterTurns
    jpeg: bytes
    """Redacted, upright, downscaled evidence JPEG (not yet written)."""
    scale: float
    """Evidence pixels per source pixel."""
    person_count: int


class InventoryError(ValueError):
    """Inputs cannot produce an inventory (bad output dir, no paired frames)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RgbSample:
    """One encoded video sample (edit list ignored): ordinal, PTS, (H, W, 3) uint8 RGB."""

    ordinal: int
    pts_s: float | None
    image: NDArray[np.uint8]


@dataclass(frozen=True, slots=True, kw_only=True)
class _ShelvingRun(ObjectInstance):
    """A structural instance whose sections can share supporting frames."""

    bounds: _Bounds

    @property
    def aabb_m(self) -> _Bounds:
        return self.bounds

    @property
    def frame_ids(self) -> tuple[FrameId, ...]:
        return tuple(sorted({s.frame_id for s in self.sightings}))


def merge_shelving_runs(
    instances: Sequence[ObjectInstance], *, up_axis: _UpAxis, max_gap: float
) -> list[ObjectInstance]:
    """Merge aligned same-class structural boxes after sighting association.

    Supply nonempty-sighting instances in one finite world coordinate frame, with
    +Y or +Z up and a nonnegative ``max_gap`` in that frame's length units.
    Each run is a connected component of original boxes (not growing envelopes).
    It carries their bounding union and all sightings, including co-visible ones;
    ``frame_ids`` counts each supporting frame once. Returns a new list ordered by
    the first input member of each run, reusing unchanged instances and sightings.
    """
    boxes = {
        i: instance.aabb_m
        for i, instance in enumerate(instances)
        if instance.label in _STRUCTURAL_LABELS
    }
    vertical = 1 if up_axis == "y" else 2
    horizontal = 2 if up_axis == "y" else 1
    remaining = set(boxes)
    merged: list[ObjectInstance] = []
    for i, instance in enumerate(instances):
        if i not in boxes:
            merged.append(instance)
            continue
        if i not in remaining:
            continue
        remaining.remove(i)
        component = [i]
        for member in component:
            neighbours = {
                j
                for j in remaining
                if instances[j].label == instance.label
                and _aligned_boxes(
                    boxes[member],
                    boxes[j],
                    vertical=vertical,
                    horizontal=horizontal,
                    max_gap=max_gap,
                )
            }
            remaining.difference_update(neighbours)
            component.extend(neighbours)
        if len(component) == 1:
            merged.append(instance)
            continue
        lows, highs = zip(*(boxes[j] for j in component), strict=True)
        x0, y0, z0 = map(min, zip(*lows, strict=True))
        x1, y1, z1 = map(max, zip(*highs, strict=True))
        merged.append(
            _ShelvingRun(
                label=instance.label,
                sightings=tuple(
                    sorted(
                        (s for j in sorted(component) for s in instances[j].sightings),
                        key=lambda s: s.frame_id,
                    )
                ),
                bounds=((x0, y0, z0), (x1, y1, z1)),
            )
        )
    return merged


def _aligned_boxes(
    first: _Bounds, second: _Bounds, *, vertical: int, horizontal: int, max_gap: float
) -> bool:
    low_a, high_a = first
    low_b, high_b = second
    spans_a = [hi - lo for lo, hi in zip(low_a, high_a, strict=True)]
    spans_b = [hi - lo for lo, hi in zip(low_b, high_b, strict=True)]
    if spans_a[0] > spans_a[horizontal] and spans_b[0] > spans_b[horizontal]:
        long, cross = 0, horizontal
    elif spans_a[horizontal] > spans_a[0] and spans_b[horizontal] > spans_b[0]:
        long, cross = horizontal, 0
    else:
        return False
    gap = max(low_a[long], low_b[long]) - min(high_a[long], high_b[long])
    # Requiring substantial transverse overlap avoids joining parallel aisles
    # or stacked fixtures just because their ends are near one another.
    return gap <= max_gap and all(
        min(high_a[axis], high_b[axis]) - max(low_a[axis], low_b[axis])
        >= 0.5 * min(spans_a[axis], spans_b[axis])
        for axis in (cross, vertical)
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class DuplicateAudit:
    same_class_pairs_below_merge_distance: int
    class_histogram: dict[str, int]


def audit_duplicates(
    instances: Sequence[ObjectInstance], *, merge_distance: float
) -> DuplicateAudit:
    """Count residual same-label pairs strictly within the association distance.

    Supply the final supported instances (nonempty sightings in one world frame)
    and the nonnegative merge distance in their length units. Counts unordered
    Euclidean centroid pairs, even if co-visible; proximity is not proof of a
    duplicate. Returns a fresh histogram (by label) and does not modify inputs.
    """
    by_class: dict[str, list[Vector3]] = {}
    for instance in instances:
        by_class.setdefault(instance.label, []).append(instance.centroid_m)
    return DuplicateAudit(
        same_class_pairs_below_merge_distance=sum(
            math.dist(first, second) < merge_distance
            for centroids in by_class.values()
            for first, second in combinations(centroids, 2)
        ),
        class_histogram={label: len(by_class[label]) for label in sorted(by_class)},
    )


def build_inventory(
    capture: Path,
    *,
    output: Path,
    samples: Iterable[RgbSample],
    sample_count: int,
    detector: Detector,
    settings: InventorySettings,
) -> InventoryResult:
    """Detect, localize, associate and write the inventory; see module docstring.

    ``samples`` must be every encoded video sample in presentation order
    (ordinals 0, 1, ...; see ``ordo.video.iter_rgb``) at source resolution;
    ``sample_count`` is their total. Pairing follows ``ordo.pairing`` (sample
    k pairs with frame ID k) and is checked on the same stream. Detection
    runs on frames whose ID is a multiple of ``settings.stride`` and that
    have pose, depth and an RGB sample. Fails before writing anything if
    ``output`` is nonempty.
    """
    started = time.perf_counter()
    if output.exists() and any(output.iterdir()):
        raise InventoryError(
            f"{output}: output directory is not empty; refusing to overwrite"
        )
    index = index_capture(capture)
    usable = {
        f for f in index.frame_ids if f in index.track.poses and f in index.depth_paths
    }
    by_ordinal = {
        k: f
        for f in index.frame_ids
        if (k := sample_for_frame(f, sample_count=sample_count)) is not None
    }
    detect_ids = {f for f in usable if int(f) % settings.stride == 0}
    without_rgb = sorted(f for f in detect_ids if f not in by_ordinal.values())
    if not usable:
        raise InventoryError(f"{capture}: no frame has both pose and depth")
    depth_shape = read_observation(index, min(usable)).depth_m.shape
    loaded = time.perf_counter()

    collector = _Collector(detector=detector, settings=settings)
    cloud_points: list[NDArray[np.float32]] = []
    cloud_colours: list[NDArray[np.uint8]] = []
    window: deque[NDArray[np.uint8]] = deque(maxlen=len(OFFSETS))
    pairing_scores: list[tuple[float, ...]] = []
    seen_samples = 0
    for sample in samples:
        if sample.ordinal != seen_samples:
            raise InventoryError(
                f"RGB sample {sample.ordinal} out of order; expected {seen_samples}"
            )
        seen_samples += 1
        height, width = sample.image.shape[:2]
        rgb_size = (width, height)
        # K's image domain: a converter's declared size wins, as in `ordo map`.
        k_size = index.track.declared_calibration_size or rgb_size
        # Pairing check on the same stream: depth k against samples k-3..k+3.
        window.append(_area_resize(sample.image, (depth_shape[0], depth_shape[1])))
        centre_id = by_ordinal.get(sample.ordinal + OFFSETS[0])
        if (
            len(window) == len(OFFSETS)
            and centre_id in usable
            and int(centre_id) % _PAIRING_CHECK_EVERY == 0
        ):
            depth = read_observation(index, centre_id, image_size=k_size).depth_m
            scores = score_offsets(depth, list(window))
            if scores is not None:
                pairing_scores.append(scores)
        frame_id = by_ordinal.get(sample.ordinal)
        if frame_id is None or frame_id not in detect_ids:
            continue
        observation = read_observation(index, frame_id, image_size=k_size)

        def localize(
            detection: Detection,
            observation: DepthObservation = observation,
            size: tuple[int, int] = rgb_size,
        ) -> Localization | None:
            return localize_detection(
                detection,
                observation,
                rgb_size_wh=size,
                max_depth_m=settings.max_depth_m,
                min_points=settings.min_points,
            )

        redacted = collector.process(
            sample.image,
            frame_id=frame_id,
            decoded_index=sample.ordinal,
            pts_s=sample.pts_s,
            timestamp_s=index.track.poses[frame_id].timestamp_s,
            quarter_turns=upright_quarter_turns(observation.camera_to_world),
            localize=localize,
        )
        if settings.write_cloud:
            points, colours = _context_points(observation, redacted)
            cloud_points.append(points)
            cloud_colours.append(colours)
    pairing = judge_pairing(pairing_scores)
    if pairing.status != "verified_by_image_check":
        warnings.warn(
            f"RGB/depth pairing {pairing.status}: {pairing.reason}", stacklevel=2
        )
    output.mkdir(parents=True, exist_ok=True)
    if settings.write_cloud:
        _write_cloud(output / "context.ply", cloud_points, cloud_colours)
    return collector.write(
        output,
        started=started,
        loaded=loaded,
        manifest={
            "version": 1,
            "title": f"Object inventory: capture {capture.name}",
            "units": "metres",
            "capture": {
                "name": capture.name,
                "export_format": index.track.export_format,
                "depth_frame_count": len(index.depth_paths),
                "pose_frame_count": len(index.track.poses),
                "video_sample_count": sample_count,
                "coordinate_frame": "native capture world (ARKit, gravity-aligned +Y up), metres",
            },
            "path_m": [
                list(index.track.poses[f].camera_to_world.translation_m)
                for f in sorted(collector.records)
            ],
        },
        pairing={
            "rule": PAIRING_RULE,
            "status": pairing.status,
            "reason": pairing.reason,
            "checked_frames": pairing.checked_frames,
            "mean_edge_correlation_by_offset": {
                f"{k:+d}": round(v, 4)
                for k, v in pairing.mean_edge_correlation_by_offset.items()
            },
            "wins_by_offset": {f"{k:+d}": v for k, v in pairing.wins_by_offset.items()},
            "sampled_frames_without_rgb": [int(f) for f in without_rgb],
            "source": "ordo.pairing (rule and image check shared with `ordo map`)",
        },
        caveats=[
            f"RGB/depth pairing status: {pairing.status} (temporal edge check only)."
        ],
        report_frames={
            "video_samples": sample_count,
            "sampled_without_rgb": len(without_rgb),
        },
        merge_distance=settings.merge_distance_m,
        shelving_gap=_SHELVING_GAP_M,
        up_axis="y",
        max_depth=settings.max_depth_m,
        name=capture.name,
    )


def build_walk_inventory(
    walk: Walk,
    *,
    output: Path,
    detector: Detector,
    settings: InventorySettings,
    merge_fraction: float = 0.12,
    progress: Callable[[int, int], None] | None = None,
) -> InventoryResult:
    """Inventory one `ordo sfm` walk: poses and fisheye cameras from its ledger,
    depth from its cloud (see ``ordo.walk_source``).

    Detection runs on every ``settings.stride``-th registered frame of the
    walk's view. Lengths are in the walk's units: with metric scale the
    merge distance is ``settings.merge_distance_m``; without it the merge
    distance is ``merge_fraction`` times the median sighting depth, a
    scale-free rule, and ``max_depth_m`` is not applied. Fails before
    writing anything if ``output`` is nonempty.
    """
    started = time.perf_counter()
    if output.exists() and any(output.iterdir()):
        raise InventoryError(
            f"{output}: output directory is not empty; refusing to overwrite"
        )
    frames = walk.frames[:: settings.stride]
    if not frames:
        raise InventoryError(f"{walk.name}: no registered frames for view {walk.view}")
    loaded = time.perf_counter()
    collector = _Collector(detector=detector, settings=settings)
    for done, frame in enumerate(frames):
        if progress is not None:
            progress(done, len(frames))
        with Image.open(frame.image) as picture:
            image = np.asarray(picture.convert("RGB"), dtype=np.uint8)
        camera = frame.camera
        if image.shape[:2] != (camera.height, camera.width):
            raise InventoryError(
                f"{frame.image}: raster {image.shape[1]}x{image.shape[0]} does not "
                f"match camera {camera.width}x{camera.height}"
            )
        points = visible_points(frame, walk.cloud_xyz)

        def localize(
            detection: Detection, points: VisiblePoints = points
        ) -> Localization | None:
            return localize_from_points(
                detection, points, min_points=settings.min_points
            )

        frame_id = f"{frame.frame_id:06d}"
        _ = collector.process(
            image,
            frame_id=frame_id,
            decoded_index=frame.frame_id,
            pts_s=frame.timestamp_s,
            timestamp_s=frame.timestamp_s,
            quarter_turns=upright_quarter_turns(frame.pose(), world_up=walk.world_up),
            localize=localize,
        )
    depths = [s.localization.median_depth_m for s in collector.sightings]
    if walk.metric:
        merge_distance = settings.merge_distance_m
        rule = "merge_distance_m (metric walk)"
        shelving_gap = _SHELVING_GAP_M
    else:
        merge_distance = merge_fraction * float(np.median(depths)) if depths else 1.0
        rule = f"{merge_fraction} x median sighting depth (scale unknown)"
        shelving_gap = (_SHELVING_GAP_M / _NOMINAL_SIGHTING_MERGE_M) * merge_distance
    units = "metres" if walk.metric else "SfM units (scale unknown)"
    up_axis = "z" if walk.world_up == (0.0, 0.0, 1.0) else "y"
    return collector.write(
        output,
        started=started,
        loaded=loaded,
        manifest={
            "version": 1,
            "title": f"Object inventory: walk {walk.name} ({walk.view}), units {units}",
            "units": units,
            "length_units": "m" if walk.metric else "sfm",
            "capture": {
                "name": walk.name,
                "view": walk.view,
                "registered_frames": len(walk.frames),
                "unregistered_frames": walk.unregistered,
                "cloud_points": len(walk.cloud_xyz),
                "camera_model": walk.frames[0].camera.model,
                "coordinate_frame": walk.world,
            },
            "path_m": [
                [float(v) for v in f.camera_to_world[:3, 3]]
                for f in frames
                if f"{f.frame_id:06d}" in collector.records
            ],
        },
        pairing={
            "rule": "RGB image and pose come from the same SfM-registered image",
            "status": "verified_by_construction",
            "reason": "poses were estimated from these exact images",
        },
        caveats=[
            "Positions use the key position_m but are in "
            + ("metres." if walk.metric else "SfM units: scale is unknown."),
            "Depth comes from SfM/stereo cloud points, not per-pixel depth.",
            f"Merge distance rule: {rule} = {merge_distance:.4g}.",
        ],
        report_frames={
            "registered": len(walk.frames),
            "unregistered": walk.unregistered,
        },
        merge_distance=merge_distance,
        shelving_gap=shelving_gap,
        up_axis=up_axis,
        max_depth=None,
        name=walk.name,
    )


class _Collector:
    """Accumulates redacted evidence and localized sightings, then writes outputs.

    Shared by every pose/depth source. ``process`` blurs people before the
    frame is encoded; nothing is written until ``write``.
    """

    def __init__(self, *, detector: Detector, settings: InventorySettings) -> None:
        self.detector = detector
        self.settings = settings
        self.records: dict[FrameId, _FrameRecord] = {}
        self.sightings: list[Sighting] = []
        self.rejected_no_depth: Counter[str] = Counter()
        self.detections_kept: Counter[str] = Counter()
        self.detect_seconds = 0.0
        self.suppressed = 0
        self.rgb_size: tuple[int, int] | None = None

    def process(
        self,
        image: NDArray[np.uint8],
        *,
        frame_id: FrameId,
        decoded_index: int,
        pts_s: float | None,
        timestamp_s: float | None,
        quarter_turns: QuarterTurns,
        localize: Callable[[Detection], Localization | None],
    ) -> NDArray[np.uint8]:
        """Detect on one source raster, blur people, localize the rest.

        Returns the person-blurred raster; callers that keep colour from this
        frame (the context cloud) must use it, never ``image``.
        """
        height, width = image.shape[:2]
        if self.rgb_size not in (None, (width, height)):
            raise InventoryError(
                f"frame {frame_id}: raster {(width, height)} != {self.rgb_size}"
            )
        self.rgb_size = (width, height)
        settings = self.settings
        tick = time.perf_counter()
        detections = detect_in_source_frame(self.detector, image, quarter_turns)
        self.detect_seconds += time.perf_counter() - tick
        people = [
            d
            for d in detections
            if d.label == PERSON_LABEL and d.score >= settings.person_score
        ]
        redacted = _blur_people(image, people)
        jpeg, scale = _encode_evidence(redacted, quarter_turns)
        self.records[frame_id] = _FrameRecord(
            frame_id=frame_id,
            decoded_index=decoded_index,
            pts_s=pts_s,
            timestamp_s=timestamp_s,
            quarter_turns=quarter_turns,
            jpeg=jpeg,
            scale=scale,
            person_count=len(people),
        )
        objects_here = [
            d
            for d in detections
            if d.label != PERSON_LABEL and d.score >= settings.min_score
        ]
        unique = suppress_same_object_duplicates(objects_here)
        self.suppressed += len(objects_here) - len(unique)
        for detection in unique:
            self.detections_kept[detection.label] += 1
            located = localize(detection)
            if located is None:
                self.rejected_no_depth[detection.label] += 1
                continue
            self.sightings.append(
                Sighting(
                    frame_id=frame_id,
                    label=detection.label,
                    score=detection.score,
                    box_px=detection.box_px,
                    mask_area_px=_area(detection),
                    localization=located,
                )
            )
        return redacted

    def write(
        self,
        output: Path,
        *,
        started: float,
        loaded: float,
        manifest: dict[str, object],
        pairing: dict[str, object],
        caveats: list[str],
        report_frames: dict[str, object],
        merge_distance: float,
        shelving_gap: float,
        up_axis: _UpAxis,
        max_depth: float | None,
        name: str,
    ) -> InventoryResult:
        """Associate sightings and write inventory.json, report.json and evidence.

        Distances are in the manifest's units (metres, or SfM units when the
        source has no metric scale).
        """
        settings = self.settings
        rgb_size = self.rgb_size
        if not self.records or rgb_size is None:
            raise InventoryError(f"{name}: no sampled frame had pose, depth and RGB")
        detected = time.perf_counter()
        instances = merge_shelving_runs(
            associate_sightings(self.sightings, merge_distance_m=merge_distance),
            up_axis=up_axis,
            max_gap=shelving_gap,
        )
        supported = [i for i in instances if len(i.frame_ids) >= settings.min_views]
        unsupported = [i for i in instances if len(i.frame_ids) < settings.min_views]
        ids = _instance_ids(supported)
        duplicates = suspected_duplicates(supported, within_m=2 * merge_distance)
        output.mkdir(parents=True, exist_ok=True)
        (output / "frames").mkdir()
        (output / "crops").mkdir()
        records = self.records
        digests: dict[FrameId, str] = {}
        for frame_id in sorted({f for i in supported for f in i.frame_ids}):
            digests[frame_id] = _write_bytes(
                output / "frames" / f"frame-{frame_id}.jpg", records[frame_id].jpeg
            )
        objects: list[dict[str, object]] = []
        for identifier, instance in zip(ids, supported, strict=True):
            best = instance.best_sighting()
            crop = _crop(records[best.frame_id], best.box_px, rgb_size)
            crop_digest = _write_bytes(output / "crops" / f"{identifier}.jpg", crop)
            objects.append(
                _object_json(
                    identifier, instance, records, digests, rgb_size, crop_digest
                )
            )
        audit = audit_duplicates(supported, merge_distance=merge_distance)
        per_class = audit.class_histogram
        detector_info = self.detector.describe()
        inventory: dict[str, object] = {
            **manifest,
            "up_axis": up_axis,
            "objects": objects,
            "inventory": {
                "pairing": pairing,
                "detector": {
                    "name": detector_info.name,
                    "version": detector_info.version,
                    "weights": detector_info.weights,
                    "weights_sha256": detector_info.weights_sha256,
                    "settings": detector_info.settings,
                },
                "thresholds": {
                    "stride": settings.stride,
                    "min_score": settings.min_score,
                    "person_blur_score": settings.person_score,
                    "merge_distance": merge_distance,
                    "shelving_max_gap": shelving_gap,
                    "min_views": settings.min_views,
                    "max_depth": max_depth,
                    "min_depth_points": settings.min_points,
                    "units": manifest.get("units"),
                },
                "association": "same-label centroid-linkage merge within merge_distance; "
                "groups that share a frame never merge in this pass; then aligned same-label "
                "structural boxes merge into shelving runs within shelving_max_gap, even "
                "if co-visible; supported = at least min_views distinct frames",
                "structural_classes": sorted(_STRUCTURAL_LABELS),
                "unsupported": [
                    {
                        "label": i.label,
                        "reason": f"seen in {len(i.frame_ids)} sampled frame(s) < min_views",
                        "frame_ids": [int(f) for f in i.frame_ids],
                        "position_m": _rounded(i.centroid_m),
                    }
                    for i in unsupported
                ],
                "suspected_duplicates": [
                    {
                        "ids": [ids[d.first], ids[d.second]],
                        "distance": round(d.distance_m, 3),
                        "co_visible": d.co_visible,
                    }
                    for d in duplicates
                ],
                "redaction": "person detections (score >= person_blur_score) are "
                "Gaussian-blurred over their box plus 10% margin and their mask before "
                "encoding; no separate face detector. Requires human review before export.",
                "evidence_review": REVIEW_PENDING,
            },
            "unavailable": [
                *caveats,
                "Evidence images are not human-reviewed.",
                "No independent ground-truth inventory; counts are detector-derived.",
            ],
        }
        (output / "inventory.json").write_text(
            json.dumps(inventory, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        finished = time.perf_counter()
        report = {
            "capture": name,
            "frames": {
                **report_frames,
                "detected": len(records),
                "stride": settings.stride,
                "with_people_blurred": sum(
                    1 for r in records.values() if r.person_count
                ),
                "person_boxes_blurred": sum(r.person_count for r in records.values()),
            },
            "detections_above_min_score": dict(sorted(self.detections_kept.items())),
            "detections_without_depth_support": dict(
                sorted(self.rejected_no_depth.items())
            ),
            "same_frame_duplicates_suppressed": self.suppressed,
            "sightings_localized": len(self.sightings),
            "pairing": {
                "status": pairing.get("status"),
                "reason": pairing.get("reason"),
            },
            "units": manifest.get("units"),
            "instances": {
                "supported": len(supported),
                "unsupported_single_view": len(unsupported),
                "supported_per_class": per_class,
                "classes": len(per_class),
                "suspected_duplicate_pairs": len(duplicates),
                "suspected_duplicate_pairs_not_co_visible": sum(
                    1 for d in duplicates if not d.co_visible
                ),
            },
            "duplicate_audit": {
                "merge_distance": merge_distance,
                "same_class_pairs_below_merge_distance": (
                    audit.same_class_pairs_below_merge_distance
                ),
                "class_histogram": per_class,
            },
            "runtime_s": {
                "load_inputs": round(loaded - started, 2),
                "detection": round(self.detect_seconds, 2),
                "decode_localize_redact_and_detect": round(detected - loaded, 2),
                "associate_and_write": round(finished - detected, 2),
                "total": round(finished - started, 2),
            },
            "host": {
                "platform": platform.platform(),
                "processor": platform.processor() or platform.machine(),
                "cpu_count": os.cpu_count(),
                "python": platform.python_version(),
            },
            "detector": detector_info.name,
        }
        (output / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return InventoryResult(
            supported=len(supported), unsupported=len(unsupported), per_class=per_class
        )


def _instance_ids(instances: list[ObjectInstance]) -> list[str]:
    counts: Counter[str] = Counter()
    ids: list[str] = []
    for instance in instances:
        counts[instance.label] += 1
        slug = re.sub(r"[^a-z0-9]+", "-", instance.label.lower()).strip("-")
        ids.append(f"{slug or 'object'}-{counts[instance.label]:02d}")
    return ids


def _rounded(vector: tuple[float, ...]) -> list[float]:
    return [round(v, 4) for v in vector]


def _object_json(
    identifier: str,
    instance: ObjectInstance,
    records: Mapping[FrameId, _FrameRecord],
    digests: Mapping[FrameId, str],
    rgb_size: tuple[int, int],
    crop_digest: str,
) -> dict[str, object]:
    low, high = instance.aabb_m
    best = instance.best_sighting()
    evidence: list[dict[str, object]] = []
    for sighting in instance.sightings:
        record = records[sighting.frame_id]
        upright = rotate_box(sighting.box_px, record.quarter_turns, size_wh=rgb_size)
        item: dict[str, object] = {
            "frame_id": int(sighting.frame_id),
            "caption": f"{sighting.label} {sighting.score:.2f}, decoded frame "
            f"{record.decoded_index}" + (" (best view)" if sighting is best else ""),
            "image": f"frames/frame-{sighting.frame_id}.jpg",
            "sha256": digests[sighting.frame_id],
            "review": REVIEW_PENDING,
            "bbox_px": [round(v * record.scale, 1) for v in upright],
            "source_bbox_px": [round(v, 1) for v in sighting.box_px],
            "score": round(sighting.score, 4),
            "position_m": _rounded(sighting.localization.centroid_m),
            "depth_points": sighting.localization.point_count,
        }
        if record.timestamp_s is not None:
            item["timestamp_s"] = record.timestamp_s
        if record.pts_s is not None:
            item["video_pts_s"] = record.pts_s
        evidence.append(item)
    return {
        "id": identifier,
        "label": instance.label,
        "position_m": _rounded(instance.centroid_m),
        "aabb_m": {"min_m": _rounded(low), "max_m": _rounded(high)},
        "views": len(instance.frame_ids),
        "confidence": round(instance.confidence, 4),
        "localization_spread_m": round(instance.spread_m, 3),
        "support": "supported",
        "best_frame_id": int(best.frame_id),
        "thumbnail": f"crops/{identifier}.jpg",
        "thumbnail_sha256": crop_digest,
        "evidence": evidence,
    }


def _area(detection: Detection) -> int:
    if detection.mask is not None:
        return int(np.count_nonzero(detection.mask))
    left, top, right, bottom = detection.box_px
    return int(max(0.0, right - left) * max(0.0, bottom - top))


def _blur_people(
    image: NDArray[np.uint8], people: list[Detection]
) -> NDArray[np.uint8]:
    """Return a copy of the source raster with every person box and mask blurred."""
    picture = Image.fromarray(image)
    if people:
        blurred = picture.filter(ImageFilter.GaussianBlur(radius=max(image.shape) / 40))
        canvas = np.zeros(image.shape[:2], dtype=bool)
        for person in people:
            left, top, right, bottom = person.box_px
            pad_x, pad_y = 0.1 * (right - left), 0.1 * (bottom - top)
            canvas[
                max(0, int(top - pad_y)) : int(bottom + pad_y) + 1,
                max(0, int(left - pad_x)) : int(right + pad_x) + 1,
            ] = True
            if person.mask is not None:
                canvas |= person.mask
        mask = Image.fromarray(canvas.astype(np.uint8) * 255)
        picture = Image.composite(blurred, picture, mask)
    return np.asarray(picture).copy()


def _encode_evidence(
    redacted: NDArray[np.uint8], quarter_turns: QuarterTurns
) -> tuple[bytes, float]:
    """Rotate an already person-blurred raster upright, downscale and encode it."""
    upright = Image.fromarray(np.ascontiguousarray(np.rot90(redacted, quarter_turns)))
    scale = min(1.0, EVIDENCE_LONG_SIDE_PX / max(upright.size))
    if scale < 1.0:
        upright = upright.resize(
            (round(upright.width * scale), round(upright.height * scale)),
            Image.Resampling.LANCZOS,
        )
    stream = io.BytesIO()
    upright.save(stream, format="JPEG", quality=85)
    return stream.getvalue(), scale


def _crop(record: _FrameRecord, box_px: BoxXYXY, rgb_size: tuple[int, int]) -> bytes:
    """Crop an instance from the already redacted evidence frame."""
    left, top, right, bottom = (
        v * record.scale
        for v in rotate_box(box_px, record.quarter_turns, size_wh=rgb_size)
    )
    with Image.open(io.BytesIO(record.jpeg)) as frame:
        pad = 0.1 * max(right - left, bottom - top)
        region = frame.crop(
            (
                max(0, int(left - pad)),
                max(0, int(top - pad)),
                min(frame.width, int(right + pad) + 1),
                min(frame.height, int(bottom + pad) + 1),
            )
        )
        stream = io.BytesIO()
        region.save(stream, format="JPEG", quality=90)
    return stream.getvalue()


def _write_bytes(path: Path, data: bytes) -> str:
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def _area_resize(image: NDArray[np.uint8], shape: tuple[int, int]) -> NDArray[np.uint8]:
    """Box-average an (H, W, 3) image to ``shape`` (rows, cols) for the pairing check."""
    channels = [_block_mean(image[..., c].astype(np.float64), shape) for c in range(3)]
    return np.clip(np.rint(np.stack(channels, axis=-1)), 0, 255).astype(np.uint8)


def _block_mean(
    image: NDArray[np.float64], shape: tuple[int, int]
) -> NDArray[np.float64]:
    h, w = shape
    rows: NDArray[np.intp] = np.linspace(0, int(image.shape[0]), h + 1).astype(np.intp)
    cols: NDArray[np.intp] = np.linspace(0, int(image.shape[1]), w + 1).astype(np.intp)
    summed = np.add.reduceat(
        np.add.reduceat(image, rows[:-1], axis=0), cols[:-1], axis=1
    )
    return summed / np.outer(np.diff(rows), np.diff(cols))


def _context_points(
    observation: DepthObservation, image: NDArray[np.uint8], *, step: int = 4
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Every ``step``-th depth pixel, coloured from the (assumed) paired RGB frame."""
    depth = np.zeros_like(observation.depth_m)
    depth[::step, ::step] = observation.depth_m[::step, ::step]
    depth.setflags(write=False)
    points = project_depth_to_world(replace(observation, depth_m=depth))
    rows, cols = np.nonzero(depth)  # same raster order as project_depth_to_world
    h, w = depth.shape
    rgb_rows = np.clip(
        np.rint(rows * image.shape[0] / h), 0, image.shape[0] - 1
    ).astype(np.intp)
    rgb_cols = np.clip(
        np.rint(cols * image.shape[1] / w), 0, image.shape[1] - 1
    ).astype(np.intp)
    return points.astype(np.float32), image[rgb_rows, rgb_cols]


def _write_cloud(
    path: Path, points: list[NDArray[np.float32]], colours: list[NDArray[np.uint8]]
) -> None:
    xyz = np.concatenate(points) if points else np.zeros((0, 3), np.float32)
    rgb = np.concatenate(colours) if colours else np.zeros((0, 3), np.uint8)
    vertex = np.empty(
        len(xyz),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ],
    )
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["r"], vertex["g"], vertex["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment native capture world metres; colour from the ordo.pairing RGB/depth pairing\n"
        f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("xb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertex.tobytes())
