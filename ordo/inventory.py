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
import os
import platform
import time
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

from ordo.capture import DepthObservation, FrameId, read_capture
from ordo.objects import (
    PERSON_LABEL,
    BoxXYXY,
    Detection,
    Detector,
    ObjectInstance,
    QuarterTurns,
    Sighting,
    associate_sightings,
    detect_in_source_frame,
    localize_detection,
    pair_depth_frame,
    pairing_rule,
    rotate_box,
    suppress_same_object_duplicates,
    suspected_duplicates,
    upright_quarter_turns,
)
from ordo.projection import project_depth_to_world
from ordo.video import RgbFrame

EVIDENCE_LONG_SIDE_PX = 960
REVIEW_PENDING = "pending_human_review"


@dataclass(frozen=True, slots=True, kw_only=True)
class InventorySettings:
    """Thresholds recorded verbatim in the inventory; all distances in metres."""

    stride: int = 5
    min_score: float = 0.4
    person_score: float = 0.1
    merge_distance_m: float = 0.5
    min_views: int = 2
    max_depth_m: float = 5.0
    min_points: int = 20
    depth_offset: int = 0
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


def build_inventory(
    capture: Path,
    *,
    output: Path,
    frames: Iterable[RgbFrame],
    video_frame_count: int,
    detector: Detector,
    settings: InventorySettings,
) -> InventoryResult:
    """Detect, localize, associate and write the inventory; see module docstring.

    ``frames`` must already be sampled at ``settings.stride`` and carry source
    rasters. Frames whose assumed depth pair is missing are counted, not
    silently dropped. Fails before writing anything if ``output`` is nonempty.
    """
    started = time.perf_counter()
    if output.exists() and any(output.iterdir()):
        raise InventoryError(
            f"{output}: output directory is not empty; refusing to overwrite"
        )
    observations = {o.frame_id: o for o in read_capture(capture)}
    loaded = time.perf_counter()

    records: dict[FrameId, _FrameRecord] = {}
    sightings: list[Sighting] = []
    rejected_no_depth: Counter[str] = Counter()
    detections_kept: Counter[str] = Counter()
    unpaired: list[int] = []
    cloud_points: list[NDArray[np.float32]] = []
    cloud_colours: list[NDArray[np.uint8]] = []
    correlation: dict[int, list[float]] = {}
    rgb_size: tuple[int, int] | None = None
    detect_seconds = 0.0
    suppressed = 0
    for frame in frames:
        frame_id = pair_depth_frame(frame.decoded_index, offset=settings.depth_offset)
        observation = observations.get(frame_id)
        if observation is None:
            unpaired.append(frame.decoded_index)
            continue
        height, width = frame.image.shape[:2]
        rgb_size = (width, height)
        _pairing_correlation(frame, observations, correlation)
        turns = upright_quarter_turns(observation.camera_to_world)
        tick = time.perf_counter()
        detections = detect_in_source_frame(detector, frame.image, turns)
        detect_seconds += time.perf_counter() - tick
        people = [
            d
            for d in detections
            if d.label == PERSON_LABEL and d.score >= settings.person_score
        ]
        jpeg, scale = _redacted_evidence(frame.image, people, turns)
        records[frame_id] = _FrameRecord(
            frame_id=frame_id,
            decoded_index=frame.decoded_index,
            pts_s=frame.pts_s,
            timestamp_s=observation.timestamp_s,
            quarter_turns=turns,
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
        suppressed += len(objects_here) - len(unique)
        for detection in unique:
            detections_kept[detection.label] += 1
            located = localize_detection(
                detection,
                observation,
                rgb_size_wh=rgb_size,
                max_depth_m=settings.max_depth_m,
                min_points=settings.min_points,
            )
            if located is None:
                rejected_no_depth[detection.label] += 1
                continue
            sightings.append(
                Sighting(
                    frame_id=frame_id,
                    label=detection.label,
                    score=detection.score,
                    box_px=detection.box_px,
                    mask_area_px=_area(detection),
                    localization=located,
                )
            )
        if settings.write_cloud:
            points, colours = _context_points(observation, frame.image)
            cloud_points.append(points)
            cloud_colours.append(colours)
    if not records or rgb_size is None:
        raise InventoryError(
            f"{capture}: no sampled RGB frame had a paired depth frame"
        )
    detected = time.perf_counter()

    instances = associate_sightings(
        sightings, merge_distance_m=settings.merge_distance_m
    )
    supported = [i for i in instances if len(i.frame_ids) >= settings.min_views]
    unsupported = [i for i in instances if len(i.frame_ids) < settings.min_views]
    ids = _instance_ids(supported)
    duplicates = suspected_duplicates(supported, within_m=2 * settings.merge_distance_m)

    mean_correlation = {k: float(np.mean(v)) for k, v in sorted(correlation.items())}
    best_offset = max(mean_correlation, key=lambda k: mean_correlation[k], default=None)
    if best_offset is not None and best_offset != settings.depth_offset:
        warnings.warn(
            f"RGB/depth edge correlation peaks at depth offset {best_offset:+d}, "
            f"not the configured {settings.depth_offset:+d}; check --depth-offset",
            stacklevel=2,
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "frames").mkdir()
    (output / "crops").mkdir()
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
            _object_json(identifier, instance, records, digests, rgb_size, crop_digest)
        )
    per_class = dict(sorted(Counter(i.label for i in supported).items()))
    detector_info = detector.describe()
    inventory = {
        "version": 1,
        "title": f"Object inventory: capture {capture.name}",
        "up_axis": "y",
        "units": "metres",
        "capture": {
            "name": capture.name,
            "rgb_size_px": list(rgb_size),
            "depth_frame_count": len(observations),
            "video_frame_count": video_frame_count,
            "coordinate_frame": "native capture world (ARKit, gravity-aligned +Y up), metres",
        },
        "path_m": [
            list(observations[f].camera_to_world.translation_m) for f in sorted(records)
        ],
        "objects": objects,
        "inventory": {
            "pairing": {
                "rule": pairing_rule(settings.depth_offset),
                "depth_offset": settings.depth_offset,
                "status": "assumed",
                "evidence": {
                    "video_frame_count": video_frame_count,
                    "depth_frame_count": len(observations),
                    "unpaired_sampled_decoded_indices": unpaired,
                    "edge_correlation_by_depth_offset": {
                        f"{k:+d}": round(v, 4) for k, v in mean_correlation.items()
                    },
                    "best_edge_correlation_offset": best_offset,
                    "note": "Mean Pearson correlation of RGB and depth gradient "
                    "magnitude for depth ID = decoded index + offset. A peak at the "
                    "configured offset is consistent with, but does not prove, "
                    "the assumed pairing.",
                },
            },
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
                "merge_distance_m": settings.merge_distance_m,
                "min_views": settings.min_views,
                "max_depth_m": settings.max_depth_m,
                "min_depth_points": settings.min_points,
            },
            "association": "same-label centroid-linkage merge within merge_distance_m; "
            "groups that share a frame never merge; supported = at least min_views frames",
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
                    "distance_m": round(d.distance_m, 3),
                    "co_visible": d.co_visible,
                }
                for d in duplicates
            ],
            "redaction": "person detections (score >= person_blur_score) are "
            "Gaussian-blurred over their box plus 10% margin before encoding; no "
            "separate face detector. Requires human review before export.",
            "evidence_review": REVIEW_PENDING,
        },
        "unavailable": [
            "RGB/depth pairing is assumed, not verified.",
            "Evidence images are not human-reviewed.",
            "No independent ground-truth inventory; counts are detector-derived.",
        ],
    }
    (output / "inventory.json").write_text(
        json.dumps(inventory, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if settings.write_cloud:
        _write_cloud(output / "context.ply", cloud_points, cloud_colours)
    finished = time.perf_counter()
    report = {
        "capture": capture.name,
        "frames": {
            "video_decoded": video_frame_count,
            "sampled_with_depth": len(records),
            "sampled_without_depth": len(unpaired),
            "stride": settings.stride,
            "with_people_blurred": sum(1 for r in records.values() if r.person_count),
        },
        "detections_above_min_score": dict(sorted(detections_kept.items())),
        "detections_without_depth_support": dict(sorted(rejected_no_depth.items())),
        "same_frame_duplicates_suppressed": suppressed,
        "sightings_localized": len(sightings),
        "pairing": {
            "depth_offset": settings.depth_offset,
            "best_edge_correlation_offset": best_offset,
        },
        "instances": {
            "supported": len(supported),
            "unsupported_single_view": len(unsupported),
            "supported_per_class": per_class,
            "classes": len(per_class),
            "suspected_duplicate_pairs": len(duplicates),
        },
        "runtime_s": {
            "load_depth_and_poses": round(loaded - started, 2),
            "detection": round(detect_seconds, 2),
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
        ids.append(f"{instance.label.replace(' ', '-')}-{counts[instance.label]:02d}")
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


def _redacted_evidence(
    image: NDArray[np.uint8], people: list[Detection], quarter_turns: QuarterTurns
) -> tuple[bytes, float]:
    """Blur people at source resolution, then rotate upright, downscale, encode."""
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
    upright = Image.fromarray(
        np.ascontiguousarray(np.rot90(np.asarray(picture), quarter_turns))
    )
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


def _pairing_correlation(
    frame: RgbFrame,
    observations: Mapping[FrameId, DepthObservation],
    correlation: dict[int, list[float]],
) -> None:
    """Accumulate RGB-vs-depth edge correlation for depth ID = decoded index + k, k in -2..2."""
    gray = frame.image.astype(np.float64).mean(axis=2)
    for offset in range(-2, 3):
        index = frame.decoded_index + offset
        if index < 0:
            continue
        observation = observations.get(pair_depth_frame(index, offset=0))
        if observation is None:
            continue
        depth = observation.depth_m
        h, w = depth.shape
        small = _block_mean(gray, (h, w))
        a = _gradient(small)
        b = _gradient(depth)
        if a.std() > 0 and b.std() > 0:
            correlation.setdefault(offset, []).append(
                float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            )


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


def _gradient(image: NDArray[np.float64]) -> NDArray[np.float64]:
    gy, gx = np.gradient(image)
    return np.hypot(gx, gy)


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
        "comment native capture world metres; colour from assumed RGB/depth pairing\n"
        f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("xb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertex.tobytes())
