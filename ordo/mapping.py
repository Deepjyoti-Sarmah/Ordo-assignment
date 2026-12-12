"""Compose a dense coloured metric map, ledger, trajectory and top-down plan.

`map_capture` is a one-shot pipeline: index → pair RGB (streamed once) →
fuse sampled frames → fit floor → render → write artifacts atomically.
"""

import csv
import json
import os
import platform
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from ordo.capture import (
    CALIBRATION_IMAGE_SIZE,
    CALIBRATION_SIZE_FILE,
    CaptureError,
    CaptureIndex,
    FrameId,
    index_capture,
    read_confidence,
    read_observation,
)
from ordo.floor import FloorFit, PlaneCandidate, fit_floor
from ordo.fusion import VoxelAccumulator, VoxelCloud
from ordo.ledger import JsonValue, RgbSample, build_ledger
from ordo.map_redaction import PersonMasker, redact_kept_frames
from ordo.pairing import (
    OFFSETS,
    RULE,
    PairingCheck,
    judge_pairing,
    sample_for_frame,
    score_offsets,
)
from ordo.projection import project_depth_to_world
from ordo.topdown import plan_basis, render_top_down
from ordo.video import VideoStream, iter_rgb, probe_video

# ARKit's gravity-aligned world convention (+Y up). Declared, not measured:
# used only to tell floor from ceiling and to report tilt.
_DECLARED_UP = (0.0, 1.0, 0.0)
_CHECK_EVERY = 6  # frames between pairing-check samples
_PLAN_HEIGHT_WINDOW_M = (-0.10, 1.80)  # drop ceiling from the plan view


@dataclass(frozen=True, slots=True, kw_only=True)
class MapOptions:
    """Fusion parameters; all lengths in metres."""

    frame_stride: int = 2
    voxel_size_m: float = 0.01
    min_confidence: int = 2
    min_view_support: int = 2
    max_depth_m: float = 5.0


def map_capture(
    capture: Path,
    *,
    output: Path,
    options: MapOptions,
    person_masker: PersonMasker | None = None,
) -> dict[str, JsonValue]:
    """Write cloud.ply, trajectory.csv, ledger.json, topdown.png, scene.json, report.json.

    Returns the report. Raises CaptureError/VideoError for invalid input and
    OSError for I/O failures; no artifact is replaced unless all are written.
    Memory holds the RGB of fused frames at depth resolution plus the cloud.
    With ``person_masker``, every fused frame is decoded again at full
    resolution and its people are blurred before it colours any point.
    """
    if options.frame_stride < 1 or not 0 <= options.min_confidence <= 2:
        raise CaptureError("frame stride must be ≥1 and min confidence 0–2")
    started = time.perf_counter()
    index = index_capture(capture)
    usable = [
        f for f in index.frame_ids if f in index.track.poses and f in index.depth_paths
    ]
    if not usable:
        raise CaptureError(f"{capture}: no frame has both pose and depth")
    depth_rows, depth_cols = read_observation(index, usable[0]).depth_m.shape
    depth_size = (depth_cols, depth_rows)
    fuse_ids = usable[:: options.frame_stride]
    video_path = capture / "rgb.mp4"
    video = probe_video(video_path) if video_path.exists() else None
    # A converter's declared K domain wins; Stray Scanner states none, and its
    # K refers to the recorded RGB stream.
    declared_size = index.track.declared_calibration_size
    if declared_size is not None:
        image_size, image_size_source = declared_size, CALIBRATION_SIZE_FILE
    elif video is not None:
        image_size, image_size_source = (video.width, video.height), "rgb.mp4 stream"
    else:
        image_size, image_size_source = CALIBRATION_IMAGE_SIZE, "assumed 1920x1440"
    pairing, rgb_by_frame, rgb_samples = _pair_rgb(
        index,
        video,
        fuse_ids=set(fuse_ids),
        usable=set(usable),
        depth_size=depth_size,
        image_size=image_size,
    )
    coloured = pairing.status == "verified_by_image_check"
    privacy: dict[str, JsonValue] = {"person_blur": "not requested"}
    if person_masker is not None:
        if coloured and video is not None:
            privacy = redact_kept_frames(
                video, rgb_by_frame, rgb_samples, person_masker
            )
        else:
            privacy = {"person_blur": "not needed: cloud is uncoloured"}
    accumulator = VoxelAccumulator(voxel_size_m=options.voxel_size_m)
    fusion_status: dict[FrameId, str] = {
        f: f"skipped: frame stride {options.frame_stride}" for f in usable
    }
    depth_counts = {"zero": 0, "low_confidence": 0, "too_far": 0, "accepted": 0}
    confidence_missing = 0
    for frame_id in fuse_ids:
        if coloured and frame_id not in rgb_by_frame:
            fusion_status[frame_id] = "excluded: no paired RGB sample"
            continue
        observation = read_observation(index, frame_id, image_size=image_size)
        if observation.depth_m.shape != (depth_rows, depth_cols):
            raise CaptureError(
                f"{index.depth_paths[frame_id]}: frame {frame_id}: inconsistent depth raster"
            )
        xyz = project_depth_to_world(observation)
        rows, cols = np.nonzero(observation.depth_m)
        keep = observation.depth_m[rows, cols] <= options.max_depth_m
        depth_counts["zero"] += observation.depth_m.size - len(rows)
        depth_counts["too_far"] += int(np.count_nonzero(~keep))
        confidence = read_confidence(index, frame_id, shape=(depth_rows, depth_cols))
        if confidence is None:
            confidence_missing += 1
        else:
            confident = confidence[rows, cols] >= options.min_confidence
            depth_counts["low_confidence"] += int(np.count_nonzero(keep & ~confident))
            keep &= confident
        depth_counts["accepted"] += int(np.count_nonzero(keep))
        if not np.isfinite(xyz).all():
            raise CaptureError(
                f"{capture}: frame {frame_id}: non-finite world coordinates"
            )
        colour = rgb_by_frame[frame_id][rows, cols][keep] if coloured else None
        accumulator.add_frame(xyz[keep], rgb=colour)
        fusion_status[frame_id] = "fused"
    raw_cloud = accumulator.result()
    cloud = _min_support(raw_cloud, options.min_view_support)
    if len(cloud.xyz_m) == 0:
        raise CaptureError(
            f"{capture}: no voxels survive the depth/confidence/support filters"
        )

    posed = sorted(index.track.poses)
    centres: NDArray[np.float64] = np.array(
        [index.track.poses[f].camera_to_world.translation_m for f in posed],
        dtype=np.float64,
    )
    floor = fit_floor(cloud.xyz_m, centres, declared_up=_DECLARED_UP)
    if floor.floor is not None:
        basis = plan_basis(
            np.array(floor.floor.normal), floor_offset_m=floor.floor.offset_m
        )
        plan_label = "floor-aligned (fitted plane)"
    else:
        up = np.array(_DECLARED_UP, dtype=np.float64)
        basis = plan_basis(up, floor_offset_m=float(np.percentile(cloud.xyz_m @ up, 1)))
        plan_label = "NOT floor-aligned: no supported floor; declared ARKit +Y used"
    gap_m = float(np.sqrt(np.square(centres[-1] - centres[0]).sum()))

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging_name:
        staging = Path(staging_name)
        _write_ply(staging / "cloud.ply", cloud)
        _write_trajectory(
            staging / "trajectory.csv", index, posed, basis.up, basis.floor_offset_m
        )
        ledger = build_ledger(
            index,
            image_size=image_size,
            depth_size=depth_size,
            rgb_samples=rgb_samples,
            rgb_missing_reason="no video"
            if video is None
            else "no encoded sample with this ordinal",
            fusion_status=fusion_status,
        )
        _write_json(staging / "ledger.json", ledger)
        plan = render_top_down(
            staging / "topdown.png",
            points_m=cloud.xyz_m,
            colours=cloud.rgb,
            camera_path_m=centres,
            basis=basis,
            height_window_m=_PLAN_HEIGHT_WINDOW_M,
            title=f"{capture.name} top-down, {plan_label}; yellow path, green start, red end",
        )
        up_axis = "y" if abs(basis.up[1]) >= abs(basis.up[2]) else "z"
        _write_json(
            staging / "scene.json",
            {
                "version": 1,
                "title": f"{capture.name} · derived from report.json (native world metres)",
                "up_axis": up_axis,
                "path_m": [[float(v) for v in c] for c in centres],
            },
        )
        elapsed = time.perf_counter() - started
        report: dict[str, JsonValue] = {
            "capture": capture.name,
            "export_format": index.track.export_format,
            "units": "metres",
            "frame": "native capture world (ARKit), camera_to_world poses as recorded",
            "options": asdict(options),
            "privacy": privacy,
            "frames": {
                "total": len(index.frame_ids),
                "posed": len(index.track.poses),
                "with_depth": len(index.depth_paths),
                "usable_pose_and_depth": len(usable),
                "considered_for_fusion": len(fuse_ids),
                "fused": sum(1 for s in fusion_status.values() if s == "fused"),
            },
            "pairing": {
                "rule": RULE,
                "status": pairing.status,
                "reason": pairing.reason,
                "checked_frames": pairing.checked_frames,
                "mean_edge_correlation_by_offset": {
                    str(k): v
                    for k, v in pairing.mean_edge_correlation_by_offset.items()
                },
                "wins_by_offset": {
                    str(k): v for k, v in pairing.wins_by_offset.items()
                },
                "video": None
                if video is None
                else {
                    "size_px": [video.width, video.height],
                    "encoded_samples": len(video.sample_pts_s),
                    "presented_with_edit_list": video.edit_list_presented,
                    "frames_without_rgb": [
                        f for f in index.frame_ids if f not in rgb_samples
                    ],
                    "frames_hidden_by_edit_list": [
                        f
                        for f in index.frame_ids
                        if (
                            k := sample_for_frame(
                                f, sample_count=len(video.sample_pts_s)
                            )
                        )
                        is not None
                        and k < len(video.sample_pts_s) - video.edit_list_presented
                    ],
                },
                "colour_applied": coloured,
                "spatial_registration": (
                    "assumed: ARKit sceneDepth is registered to capturedImage with the "
                    "same field of view; RGB is area-resampled to the depth raster"
                ),
            },
            "calibration": {
                "image_size_px": list(image_size),
                "image_size_source": image_size_source,
                "depth_size_px": list(depth_size),
                "distortion": "not applied",
            },
            "depth_samples": {
                **depth_counts,
                "frames_without_confidence": confidence_missing,
            },
            "cloud": {
                "points": len(cloud.xyz_m),
                "voxels_before_support_filter": len(raw_cloud.xyz_m),
                "voxel_size_m": options.voxel_size_m,
                "coloured": cloud.rgb is not None,
                "view_support": _support_summary(cloud.view_support),
                "bounds_min_m": [float(v) for v in cloud.xyz_m.min(axis=0)],
                "bounds_max_m": [float(v) for v in cloud.xyz_m.max(axis=0)],
                "gaps": "unobserved space is empty; no interpolation or densification",
            },
            "floor": _floor_json(floor),
            "plan": {
                "label": plan_label,
                "basis": {
                    "right": list(basis.right),
                    "forward": list(basis.forward),
                    "up": list(basis.up),
                },
                "floor_offset_m": basis.floor_offset_m,
                "pixel_m": plan.pixel_m,
                "size_px": [plan.width_px, plan.height_px],
                "plan_origin_m": list(plan.plan_origin_m),
                "height_window_m": list(plan.height_window_m),
                "points_drawn": plan.points_drawn,
            },
            "trajectory": {
                "posed_frames": len(posed),
                "path_length_m": float(
                    np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()
                ),
                "start_end_gap_m": gap_m,
                "start_end_gap_note": (
                    "distance between first and last camera positions; return to start "
                    "is not verified, so this is not a loop-closure drift measurement"
                ),
            },
            "viewer_manifest": {
                "file": "scene.json",
                "up_axis": up_axis,
                "derived": True,
            },
            "runtime_s": elapsed,
            "hardware": _hardware(),
            "not_verified": [
                "absolute scale accuracy (no tape measurements)",
                "spatial RGB-depth registration beyond ARKit's documented alignment",
                "pose accuracy / drift (poses used as recorded)",
                "floor vs ceiling identity relies on the declared ARKit +Y convention",
            ],
        }
        _write_json(staging / "report.json", report)
        for name in (
            "cloud.ply",
            "trajectory.csv",
            "ledger.json",
            "topdown.png",
            "scene.json",
            "report.json",
        ):
            (staging / name).replace(output / name)
    return report


def _pair_rgb(
    index: CaptureIndex,
    video: VideoStream | None,
    *,
    fuse_ids: set[FrameId],
    usable: set[FrameId],
    depth_size: tuple[int, int],
    image_size: tuple[int, int],
) -> tuple[PairingCheck, dict[FrameId, NDArray[np.uint8]], dict[FrameId, RgbSample]]:
    """Stream the video once: keep fused frames' RGB and score the pairing rule."""
    if video is None:
        return (
            PairingCheck(
                status="unavailable",
                checked_frames=0,
                mean_edge_correlation_by_offset={},
                wins_by_offset={},
                reason="capture has no rgb.mp4",
            ),
            {},
            {},
        )
    count = len(video.sample_pts_s)
    samples = {
        f: RgbSample(ordinal=k, pts_s=video.sample_pts_s[k])
        for f in index.frame_ids
        if (k := sample_for_frame(f, sample_count=count)) is not None
    }
    by_ordinal = {s.ordinal: f for f, s in samples.items()}
    check_ids = {f for f in usable if f in samples and int(f) % _CHECK_EVERY == 0}
    window: deque[tuple[int, NDArray[np.uint8]]] = deque(maxlen=len(OFFSETS))
    kept: dict[FrameId, NDArray[np.uint8]] = {}
    scores: list[tuple[float, ...]] = []
    width, height = depth_size
    for ordinal, rgb in enumerate(iter_rgb(video.path, width=width, height=height)):
        frame_id = by_ordinal.get(ordinal)
        if frame_id in fuse_ids:
            kept[frame_id] = rgb
        window.append((ordinal, rgb))
        centre = ordinal + OFFSETS[0]  # OFFSETS is symmetric
        centre_id = by_ordinal.get(centre)
        if len(window) == len(OFFSETS) and centre_id in check_ids:
            depth = read_observation(index, centre_id, image_size=image_size).depth_m
            result = score_offsets(depth, [image for _, image in window])
            if result is not None:
                scores.append(result)
    return judge_pairing(scores), kept, samples


def _min_support(cloud: VoxelCloud, minimum: int) -> VoxelCloud:
    keep = cloud.view_support >= minimum
    return VoxelCloud(
        voxel_size_m=cloud.voxel_size_m,
        xyz_m=cloud.xyz_m[keep],
        rgb=cloud.rgb[keep] if cloud.rgb is not None else None,
        view_support=cloud.view_support[keep],
        point_support=cloud.point_support[keep],
    )


def _write_ply(path: Path, cloud: VoxelCloud) -> None:
    n = len(cloud.xyz_m)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if cloud.rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    fields += [("view_support", "<u2")]
    vertices = np.zeros(n, dtype=fields)
    for axis, name in enumerate("xyz"):
        vertices[name] = cloud.xyz_m[:, axis]
    if cloud.rgb is not None:
        for channel, name in enumerate(("red", "green", "blue")):
            vertices[name] = cloud.rgb[:, channel]
    vertices["view_support"] = np.minimum(cloud.view_support, np.iinfo(np.uint16).max)
    types = {"<f4": "float", "u1": "uchar", "<u2": "ushort"}
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment ordo map: native capture world, metres; voxel centroids\n"
        f"comment voxel_size_m {cloud.voxel_size_m}\n"
        "comment view_support = distinct source frames observing the voxel\n"
        f"element vertex {n}\n"
        + "".join(f"property {types[t]} {name}\n" for name, t in fields)
        + "end_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertices.tobytes())


def _write_trajectory(
    path: Path,
    index: CaptureIndex,
    posed: list[FrameId],
    up: tuple[float, float, float],
    floor_offset_m: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frame_id",
                "timestamp_s",
                "x_m",
                "y_m",
                "z_m",
                "height_above_plan_floor_m",
            ]
        )
        for frame_id in posed:
            pose = index.track.poses[frame_id]
            t = pose.camera_to_world.translation_m
            height = sum(a * b for a, b in zip(t, up, strict=True)) - floor_offset_m
            writer.writerow(
                [
                    frame_id,
                    f"{pose.timestamp_s:.9f}",
                    *(f"{v:.6f}" for v in t),
                    f"{height:.4f}",
                ]
            )


def _write_json(path: Path, value: JsonValue) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _support_summary(support: NDArray[np.int64]) -> dict[str, JsonValue]:
    return {
        "min": int(support.min()),
        "median": float(np.median(support)),
        "p90": float(np.percentile(support, 90)),
        "max": int(support.max()),
    }


def _floor_json(fit: FloorFit) -> dict[str, JsonValue]:
    def candidate(c: PlaneCandidate) -> JsonValue:
        plain: JsonValue = json.loads(json.dumps(asdict(c)))
        return plain

    return {
        "status": fit.status,
        "method": "sequential RANSAC planes on fused voxels, least-squares refined",
        "inlier_threshold_m": fit.inlier_threshold_m,
        "declared_up_for_disambiguation": list(fit.declared_up),
        "floor": None if fit.floor is None else candidate(fit.floor),
        "candidates": [candidate(c) for c in fit.candidates],
    }


def _hardware() -> dict[str, JsonValue]:
    cpu = platform.processor() or None
    memory_gib: float | None = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_gib = int(line.split()[1]) / 1024**2
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "memory_gib": memory_gib,
        "os": platform.platform(),
        "python": platform.python_version(),
        "gpu_used": False,
    }
