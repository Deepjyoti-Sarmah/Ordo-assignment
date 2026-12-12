"""Per-source-frame ledger: time, calibration, pose, and paired media, with gaps explicit.

Every frame ID present in odometry or depth gets exactly one record. A
missing pose is null with a reason; no pose is interpolated.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from ordo.capture import (
    CameraIntrinsics,
    CaptureIndex,
    FrameId,
    PoseRecord,
    scale_intrinsics,
)

type JsonValue = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class RgbSample:
    """The video sample paired with a frame and its edit-list-free PTS."""

    ordinal: int
    pts_s: float


def build_ledger(
    index: CaptureIndex,
    *,
    image_size: tuple[int, int],
    depth_size: tuple[int, int] | None,
    rgb_samples: Mapping[FrameId, RgbSample],
    rgb_missing_reason: str,
    fusion_status: Mapping[FrameId, str],
) -> dict[str, JsonValue]:
    """Return the JSON-ready ledger.

    `image_size`/`depth_size` are (width, height) of the domain K refers to and
    of the depth raster. Poses are camera-to-world 4×4 row-major matrices
    (column vectors, world = T @ camera, metres, optical camera axes).
    """
    records: list[JsonValue] = []
    for frame_id in index.frame_ids:
        pose = index.track.poses.get(frame_id)
        depth = index.depth_paths.get(frame_id)
        confidence = index.confidence_paths.get(frame_id)
        k_image = (
            pose.image_intrinsics
            if pose and pose.image_intrinsics
            else index.track.shared_calibration
        )
        rgb = rgb_samples.get(frame_id)
        record: dict[str, JsonValue] = {
            "frame_id": frame_id,
            "timestamp_s": pose.timestamp_s if pose else None,
            "pose": None if pose is None else _pose(pose),
            "pose_missing_reason": None
            if pose
            else "no odometry row for this frame ID",
            "intrinsics_image_px": _k(k_image),
            "intrinsics_source": "odometry row"
            if pose and pose.image_intrinsics
            else "camera_matrix.csv (shared)",
            "intrinsics_depth_px": _k(
                scale_intrinsics(k_image, image_size=image_size, raster_size=depth_size)
            )
            if depth_size
            else None,
            "depth": f"depth/{depth.name}" if depth else None,
            "depth_missing_reason": None if depth else "no depth PNG for this frame ID",
            "confidence": f"confidence/{confidence.name}" if confidence else None,
            "rgb": None
            if rgb is None
            else {"video_sample": rgb.ordinal, "pts_s": rgb.pts_s},
            "rgb_missing_reason": None if rgb else rgb_missing_reason,
            "fusion": fusion_status.get(
                frame_id, "not considered: missing pose or depth"
            ),
        }
        records.append(record)
    ids = index.frame_ids
    posed = [frame_id in index.track.poses for frame_id in ids]
    run, longest_run = 0, 0
    longest_span: tuple[FrameId | None, FrameId | None] | None = None
    longest_span_s: float | None = None
    for i, has_pose in enumerate(posed):
        run = 0 if has_pose else run + 1
        if run and run >= longest_run:
            longest_run = run
            before = ids[i - run] if i - run >= 0 else None
            after = ids[i + 1] if i + 1 < len(ids) else None
            longest_span = (before, after)
    if longest_span is not None and None not in longest_span:
        before, after = longest_span
        assert before is not None and after is not None
        longest_span_s = (
            index.track.poses[after].timestamp_s - index.track.poses[before].timestamp_s
        )
    return {
        "transform": "camera_to_world, row-major 4x4, column vectors (world = T @ camera)",
        "camera_axes": "optical: +X right, +Y down, +Z forward",
        "world": "native capture (ARKit) world, metres; no refinement or rescaling",
        "image_size_px": list(image_size),
        "depth_size_px": list(depth_size) if depth_size else None,
        "summary": {
            "frames": len(ids),
            "posed": sum(posed),
            "pose_coverage": sum(posed) / len(ids) if ids else 0.0,
            "with_depth": sum(1 for f in ids if f in index.depth_paths),
            "with_rgb": sum(1 for f in ids if f in rgb_samples),
            "fused": sum(1 for s in fusion_status.values() if s == "fused"),
            "longest_missing_pose_run_frames": longest_run,
            "longest_missing_pose_span_s": longest_span_s,
            "longest_missing_pose_span_definition": (
                "odometry time between the posed frames bracketing the longest "
                "missing run; null if no run or the run is unbounded"
            ),
        },
        "frames": records,
    }


def _k(k: CameraIntrinsics) -> dict[str, JsonValue]:
    return {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy}


def _pose(pose: PoseRecord) -> dict[str, JsonValue]:
    rows: list[JsonValue] = [
        [*row, t]
        for row, t in zip(
            pose.camera_to_world.rotation,
            pose.camera_to_world.translation_m,
            strict=True,
        )
    ]
    rows.append([0.0, 0.0, 0.0, 1.0])
    return {"camera_to_world": rows}
