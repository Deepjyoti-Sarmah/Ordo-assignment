"""Fill a capture's missing depth with scale-checked monocular estimates.

The output is a separate Stray Scanner-layout export (``depth/``,
``confidence/``, ``odometry.csv``, ``camera_matrix.csv`` and links to the
source ``rgb.mp4``/``imu.csv``) that ``ordo.capture.read_capture`` reads like
sensor depth. ``depth_provenance.json`` labels every raster
``estimated_monocular`` and records the scale fit and consistency checks.
"""

import json
import os
import platform
import shutil
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ordo.capture import (
    CALIBRATION_SIZE_FILE,
    CameraIntrinsics,
    CameraToWorld,
    CaptureError,
    FrameId,
    index_capture,
    read_camera_track,
    read_confidence,
    read_observation,
    write_pose_subset,
)
from ordo.depth_scale import (
    DepthErrorSummary,
    ScaleFit,
    fit_depth_scale,
    neighbour_consistency,
    sample_depth_bilinear,
    summarize_errors,
    triangulate_depths,
)
from ordo.pairing import RULE, sample_for_frame
from ordo.video import VideoStream, iter_rgb, probe_video

type ScaleMode = Literal["capture", "frame", "none"]
type VoteVerdict = Literal["agrees", "ambiguous"]
SCALE_MODES: tuple[ScaleMode, ...] = ("capture", "frame", "none")

DEPTH_WIDTH = 256  # Matches the Stray Scanner LiDAR raster width.
MAX_DEPTH_M = 20.0  # Upper bound of the indoor metric model's output.
_FEATURE_WIDTH = 960  # ORB runs on half-width 1920×1440 frames.
_MIN_BASELINE_M = 0.10
_PARTNER_WINDOW = 15  # Frames searched ahead for a wide-baseline partner.
_OFFSETS: tuple[int, ...] = (-2, -1, 0, 1, 2)
_VOTE_ANCHORS = 12
_VOTE_GAP = 6
_EDGE_RELATIVE_STEP = 0.10  # Neighbour depth jump marking a likely flying pixel.


class DepthEstimator(Protocol):
    """Monocular depth source; the real model lives in ``ordo.depth_model``."""

    @property
    def provenance(self) -> Mapping[str, object]: ...

    def estimate_depth_m(
        self, rgb: NDArray[np.uint8], *, width: int, height: int
    ) -> NDArray[np.float32]:
        """Return (height, width) axial depth in metres for an RGB image."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class _Features:
    frame_id: FrameId
    keypoints_px: NDArray[np.float64]
    descriptors: NDArray[np.uint8]


def estimate_capture_depth(
    capture: Path,
    *,
    output: Path,
    estimator: DepthEstimator,
    stride: int = 1,
    scale_mode: ScaleMode = "capture",
) -> dict[str, object]:
    """Write estimated depth for every ``stride``-th posed frame; return the report.

    RGB pairs with poses by ``ordo.pairing``'s rule (raw video sample k, MP4
    edit list ignored, is frame ID k), decoded by ``ordo.video``. As a
    cross-check, offsets −2…2 between sample ordinal and pose ID are voted by
    how many ORB matches triangulate consistently with the poses; the votes
    are reported, and a clear winner other than 0 raises CaptureError because
    the rule would mis-pair this video. Each selected frame is triangulated
    against the next frame ≥10 cm away (within 15 frames), whether or not
    that frame is selected.
    Raw model depth for selected frames is held in memory (≈200 kB/frame).
    ``output`` must not exist; it is staged beside itself and renamed when
    complete, so an interrupted run leaves no partial export. Raises
    CaptureError for invalid inputs and ValueError for bad arguments.
    """
    if stride < 1:
        raise ValueError("stride must be ≥ 1")
    source = capture.resolve()
    target = output.resolve()
    if target == source or source in target.parents:
        raise ValueError(f"{output}: output must be outside the source capture")
    if output.exists():
        raise ValueError(f"{output}: already exists; refusing to overwrite")
    started = time.perf_counter()
    track = read_camera_track(capture)
    poses = {fid: pose.camera_to_world for fid, pose in track.poses.items()}
    width, height = track.calibration_size
    depth_size = (DEPTH_WIDTH, round(DEPTH_WIDTH * height / width))
    depth_k = track.intrinsics_for(width=depth_size[0], height=depth_size[1])
    feature_k = track.intrinsics_for(
        width=_FEATURE_WIDTH, height=round(_FEATURE_WIDTH * height / width)
    )
    video = probe_video(capture / "rgb.mp4")
    if (video.width, video.height) != (width, height):
        raise CaptureError(
            f"{video.path}: RGB is {video.width}×{video.height},"
            f" calibration is {width}×{height}"
        )
    sample_count = len(video.sample_pts_s)
    frame_by_sample = {
        k: fid
        for fid in poses
        if (k := sample_for_frame(fid, sample_count=sample_count)) is not None
    }
    votes = _pairing_votes(video, poses, intrinsics=feature_k)
    winner = _vote_winner(votes)
    if winner is not None and winner != 0:
        raise CaptureError(
            f"{video.path}: triangulation votes {votes} favour pose ID = sample"
            f" ordinal + {winner}, contradicting the pairing rule ({RULE})"
        )
    verdict: VoteVerdict = "agrees" if winner == 0 else "ambiguous"
    frame_ids = sorted(track.poses)[::stride]
    if not frame_ids:
        raise CaptureError(f"{capture}: no posed frames to estimate")
    selected = set(frame_ids)

    raw_depth: dict[FrameId, NDArray[np.float32]] = {}
    samples: dict[FrameId, list[tuple[float, float]]] = {fid: [] for fid in frame_ids}
    pending: list[_Features] = []
    pairs_used = 0
    model_seconds: list[float] = []
    orb = cv2.ORB.create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    last_sample = max(int(fid) for fid in frame_ids) + _PARTNER_WINDOW
    for sample, rgb in _decode(video, last_sample=last_sample):
        frame_id = frame_by_sample.get(sample)
        if frame_id is None or not (pending or frame_id in selected):
            continue
        features = _detect(orb, rgb, frame_id=frame_id)
        waiting: list[_Features] = []
        for earlier in pending:
            if int(frame_id) - int(earlier.frame_id) > _PARTNER_WINDOW:
                continue  # No wide-enough baseline nearby; frame keeps no samples.
            if _baseline_m(earlier, features, poses) < _MIN_BASELINE_M:
                waiting.append(earlier)
                continue
            pairs_used += 1
            _collect_samples(
                matcher,
                earlier,
                features,
                intrinsics=feature_k,
                poses=poses,
                raw_depth=raw_depth,
                samples=samples,
                feature_to_depth=depth_size[0] / _FEATURE_WIDTH,
            )
        pending = waiting
        if frame_id in selected:
            tick = time.perf_counter()
            depth = estimator.estimate_depth_m(
                rgb, width=depth_size[0], height=depth_size[1]
            )
            model_seconds.append(time.perf_counter() - tick)
            if depth.shape != (depth_size[1], depth_size[0]):
                raise CaptureError(
                    f"frame {frame_id}: estimator returned {depth.shape}"
                )
            raw_depth[frame_id] = depth
            pending.append(features)
    # Trailing poses past the end of the video are dropped and reported;
    # a gap inside the decoded range means the pairing is broken.
    missing = [fid for fid in frame_ids if fid not in raw_depth]
    if missing and (not raw_depth or min(missing) < max(raw_depth)):
        raise CaptureError(
            f"{video.path}: no decoded RGB for frames {missing[:5]} ({len(missing)} missing)"
        )
    frame_ids = [fid for fid in frame_ids if fid in raw_depth]

    pooled = np.array([pair for fid in frame_ids for pair in samples[fid]]).reshape(
        -1, 2
    )
    capture_fit = fit_depth_scale(pooled[:, 0], pooled[:, 1])
    frame_fits = {
        fid: fit_depth_scale(
            np.array([s[0] for s in samples[fid]]),
            np.array([s[1] for s in samples[fid]]),
        )
        for fid in frame_ids
    }
    scales: dict[ScaleMode, dict[FrameId, float]] = {
        mode: _scales(mode, frame_ids, capture_fit=capture_fit, frame_fits=frame_fits)
        for mode in SCALE_MODES
    }
    applied = scales[scale_mode]
    scaled = {fid: raw_depth[fid] * applied[fid] for fid in frame_ids}

    consistency: list[NDArray[np.float64]] = []
    references: list[NDArray[np.float64]] = []
    for a, b in zip(frame_ids, frame_ids[1:], strict=False):
        error, reference = _pair_consistency(
            scaled[a],
            scaled[b],
            intrinsics=depth_k,
            pose_a=poses[a],
            pose_b=poses[b],
        )
        consistency.append(error)
        references.append(reference)

    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "depth").mkdir(parents=True)
    (staging / "confidence").mkdir()
    for fid in frame_ids:
        depth_mm, confidence = encode_depth(scaled[fid])
        Image.fromarray(depth_mm).save(staging / "depth" / f"{fid}.png")
        Image.fromarray(confidence).save(staging / "confidence" / f"{fid}.png")
    write_pose_subset(
        capture, frame_ids=set(frame_ids), output=staging / "odometry.csv"
    )
    for name in ("camera_matrix.csv", CALIBRATION_SIZE_FILE):
        if (capture / name).exists():
            shutil.copyfile(capture / name, staging / name)
    for name in ("rgb.mp4", "imu.csv"):
        if (capture / name).exists():
            # Links keep source media in one place; nothing is copied or modified.
            (staging / name).symlink_to((capture / name).resolve())

    report: dict[str, object] = {
        "depth_source": "estimated_monocular",
        "warning": "Model-estimated depth, not sensor depth; scale fitted to"
        " triangulated features from the recorded AR poses.",
        "source_capture": str(source),
        "model": dict(estimator.provenance),
        "rgb_pairing": {
            "rule": RULE,
            "decoder": "ffmpeg, MP4 edit list ignored (ordo.video)",
            "encoded_samples": sample_count,
            "presented_with_edit_list": video.edit_list_presented,
            "offset": 0,
            "cross_check": {
                "method": "ORB matches triangulating within 1.5 px for pose ID ="
                " sample ordinal + offset",
                "expected_offset": 0,
                "vote_winner": winner,
                "verdict": verdict,
                "triangulation_votes": {str(k): v for k, v in votes.items()},
            },
        },
        "frames": {
            "stride": stride,
            "count": len(frame_ids),
            "dropped_after_video_end": missing,
            "first": frame_ids[0],
            "last": frame_ids[-1],
        },
        "depth_raster": {
            "width": depth_size[0],
            "height": depth_size[1],
            "units": "uint16 millimetres, 0 = no estimate",
            "max_depth_m": MAX_DEPTH_M,
            "confidence": "heuristic: 0 invalid, 1 depth discontinuity, 2 smooth",
        },
        "scale": {
            "mode": scale_mode,
            "method": "median log ratio of triangulated ORB depth to model depth;"
            f" partner ≥{_MIN_BASELINE_M} m away, ≥1° parallax, ≤1.5 px reprojection",
            "pairs_triangulated": pairs_used,
            "capture_fit": _fit_json(capture_fit),
            "frames_with_own_fit": sum(fit is not None for fit in frame_fits.values()),
            "per_frame_scale": {fid: round(applied[fid], 5) for fid in frame_ids},
        },
        "neighbour_consistency": _summary_json(_summarize_many(consistency, references))
        | {
            "pairs": len(consistency),
            "note": "Back-projected depth of frame i compared with frame i+1;"
            " occlusions are not masked.",
        },
        "sensor_depth_comparison": _compare_sensor_depth(
            capture, frame_ids=frame_ids, raw_depth=raw_depth, scales=scales
        ),
        "runtime": {
            "total_seconds": round(time.perf_counter() - started, 3),
            "model_seconds_per_frame_mean": round(float(np.mean(model_seconds)), 4),
            "model_seconds_per_frame_p90": round(
                float(np.percentile(model_seconds, 90)), 4
            ),
        },
        "hardware": hardware_summary()
        | {"load_average_1m_at_end": round(os.getloadavg()[0], 2)},
    }
    (staging / "depth_provenance.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    staging.rename(output)
    return report


def encode_depth(
    depth_m: NDArray[np.floating],
) -> tuple[NDArray[np.uint16], NDArray[np.uint8]]:
    """Encode metres as uint16 mm with a 0/1/2 confidence raster.

    Non-finite, non-positive, or beyond-range estimates become 0 mm with
    confidence 0. Pixels with a valid neighbour more than 10 % away get 1,
    because monocular models smear depth across object boundaries.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0) & (depth <= MAX_DEPTH_M)
    clean = np.where(valid, depth, 0.0)
    # Steps are measured only between two valid neighbours; holes are not edges.
    across = np.where(valid[:, 1:] & valid[:, :-1], np.abs(np.diff(clean, axis=1)), 0)
    down = np.where(valid[1:] & valid[:-1], np.abs(np.diff(clean, axis=0)), 0)
    step = np.zeros_like(clean)
    step[:, :-1] = np.maximum(step[:, :-1], across)
    step[:, 1:] = np.maximum(step[:, 1:], across)
    step[:-1] = np.maximum(step[:-1], down)
    step[1:] = np.maximum(step[1:], down)
    with np.errstate(divide="ignore", invalid="ignore"):
        edge = step / clean > _EDGE_RELATIVE_STEP
    confidence = np.where(valid, np.where(edge, 1, 2), 0).astype(np.uint8)
    depth_mm = np.rint(clean * 1000.0).astype(np.uint16)
    return depth_mm, confidence


def hardware_summary() -> dict[str, object]:
    """CPU model, logical cores and RAM of this machine (best effort on Linux)."""
    cpu = platform.processor() or platform.machine()
    ram_gib: float | None = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / 1024**2, 1)
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "ram_gib": ram_gib,
        "platform": platform.platform(),
        "accelerator": "none (CPU only)",
    }


def _decode(
    video: VideoStream, *, last_sample: int
) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    """Yield (raw sample ordinal, RGB) up to ``last_sample`` or the end of the video.

    Closing the generator early stops the ffmpeg decoder.
    """
    samples = iter_rgb(video.path, width=video.width, height=video.height)
    try:
        for ordinal, rgb in enumerate(samples):
            if ordinal > last_sample:
                return
            yield ordinal, rgb
    finally:
        samples.close()


def _pairing_votes(
    video: VideoStream,
    poses: Mapping[FrameId, CameraToWorld],
    *,
    intrinsics: CameraIntrinsics,
) -> dict[int, int]:
    """Count pose-consistent triangulations for each candidate RGB↔pose offset.

    Uses only RGB and the recorded poses: with the wrong pairing, matches
    rarely reproject within 1.5 px in both views.
    """
    count = len(poses)
    span = count - _VOTE_GAP - 2 * max(_OFFSETS)
    if span <= 0:
        return {offset: 0 for offset in _OFFSETS}
    anchors = sorted(
        {round(i * span / _VOTE_ANCHORS) + max(_OFFSETS) for i in range(_VOTE_ANCHORS)}
    )
    wanted = set(anchors) | {a + _VOTE_GAP for a in anchors}
    orb = cv2.ORB.create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    features: dict[int, _Features] = {}
    for index, rgb in _decode(video, last_sample=max(wanted)):
        if index in wanted:
            features[index] = _detect(orb, rgb, frame_id=f"{index:06d}")
    votes: dict[int, int] = {offset: 0 for offset in _OFFSETS}
    for anchor in anchors:
        a, b = features.get(anchor), features.get(anchor + _VOTE_GAP)
        if a is None or b is None:
            continue
        pixels_a, pixels_b = _match(matcher, a, b)
        for offset in _OFFSETS:
            pose_a = poses.get(f"{anchor + offset:06d}")
            pose_b = poses.get(f"{anchor + _VOTE_GAP + offset:06d}")
            if pose_a is None or pose_b is None or not len(pixels_a):
                continue
            result = triangulate_depths(
                pixels_a, pixels_b, intrinsics=intrinsics, pose_a=pose_a, pose_b=pose_b
            )
            votes[offset] += len(result.index)
    return votes


def _vote_winner(votes: Mapping[int, int]) -> int | None:
    """The offset with ≥1.5× the runner-up's votes, or None when ambiguous."""
    ranked = sorted(votes.items(), key=lambda item: item[1], reverse=True)
    best, runner_up = ranked[0], ranked[1]
    return best[0] if best[1] >= 1.5 * max(runner_up[1], 1) else None


def _detect(orb: cv2.ORB, rgb: NDArray[np.uint8], *, frame_id: FrameId) -> _Features:
    height = round(_FEATURE_WIDTH * rgb.shape[0] / rgb.shape[1])
    gray = cv2.cvtColor(
        cv2.resize(rgb, (_FEATURE_WIDTH, height), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float64).reshape(-1, 2)
    # OpenCV returns None descriptors when no keypoint survives.
    codes = (
        np.asarray(descriptors, dtype=np.uint8)
        if len(keypoints)
        else np.zeros((0, 32), dtype=np.uint8)
    )
    return _Features(frame_id=frame_id, keypoints_px=points, descriptors=codes)


def _baseline_m(
    a: _Features, b: _Features, poses: Mapping[FrameId, CameraToWorld]
) -> float:
    return float(
        np.linalg.norm(
            np.subtract(
                poses[a.frame_id].translation_m, poses[b.frame_id].translation_m
            )
        )
    )


def _match(
    matcher: cv2.BFMatcher, a: _Features, b: _Features
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lowe-ratio ORB matches as (N, 2) pixel arrays in A and B."""
    if len(a.descriptors) < 2 or len(b.descriptors) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    good = [
        pair[0]
        for pair in matcher.knnMatch(a.descriptors, b.descriptors, k=2)
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]
    return (
        a.keypoints_px[[m.queryIdx for m in good]].reshape(-1, 2),
        b.keypoints_px[[m.trainIdx for m in good]].reshape(-1, 2),
    )


def _collect_samples(
    matcher: cv2.BFMatcher,
    a: _Features,
    b: _Features,
    *,
    intrinsics: CameraIntrinsics,
    poses: Mapping[FrameId, CameraToWorld],
    raw_depth: Mapping[FrameId, NDArray[np.float32]],
    samples: dict[FrameId, list[tuple[float, float]]],
    feature_to_depth: float,
) -> None:
    """Append (triangulated, model) depth pairs at A's matched pixels."""
    pixels_a, pixels_b = _match(matcher, a, b)
    if not len(pixels_a):
        return
    result = triangulate_depths(
        pixels_a,
        pixels_b,
        intrinsics=intrinsics,
        pose_a=poses[a.frame_id],
        pose_b=poses[b.frame_id],
    )
    # Same integer-pixel scaling rule as the intrinsics (ordo.capture).
    estimate = sample_depth_bilinear(
        raw_depth[a.frame_id], pixels_a[result.index] * feature_to_depth
    )
    samples[a.frame_id].extend(
        (float(t), float(e))
        for t, e in zip(result.depth_a_m, estimate, strict=True)
        if np.isfinite(e) and e > 0
    )


def _scales(
    mode: ScaleMode,
    frame_ids: list[FrameId],
    *,
    capture_fit: ScaleFit | None,
    frame_fits: Mapping[FrameId, ScaleFit | None],
) -> dict[FrameId, float]:
    if mode == "none":
        return dict.fromkeys(frame_ids, 1.0)
    if capture_fit is None:
        raise CaptureError(
            "too few triangulated features to fit a scale; rerun with --scale none"
            " to keep unverified model scale"
        )
    if mode == "capture":
        return dict.fromkeys(frame_ids, capture_fit.scale)
    # Frames without enough of their own samples fall back to the capture scale.
    return {
        fid: fit.scale if (fit := frame_fits[fid]) is not None else capture_fit.scale
        for fid in frame_ids
    }


def _pair_consistency(
    depth_a: NDArray[np.float32],
    depth_b: NDArray[np.float32],
    *,
    intrinsics: CameraIntrinsics,
    pose_a: CameraToWorld,
    pose_b: CameraToWorld,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    a = np.where(depth_a <= MAX_DEPTH_M, depth_a, 0)
    b = np.where(depth_b <= MAX_DEPTH_M, depth_b, 0)
    return neighbour_consistency(
        a, b, intrinsics=intrinsics, pose_a=pose_a, pose_b=pose_b
    )


def _summarize_many(
    errors: list[NDArray[np.float64]], references: list[NDArray[np.float64]]
) -> DepthErrorSummary | None:
    if not errors:
        return None
    return summarize_errors(np.concatenate(errors), np.concatenate(references))


def _compare_sensor_depth(
    capture: Path,
    *,
    frame_ids: list[FrameId],
    raw_depth: Mapping[FrameId, NDArray[np.float32]],
    scales: Mapping[ScaleMode, Mapping[FrameId, float]],
) -> dict[str, object]:
    """Evaluation only: sensor depth never feeds the scale fit."""
    if not (capture / "depth").is_dir():
        return {"status": "unavailable", "reason": "capture has no sensor depth"}
    index = index_capture(capture)
    errors: dict[ScaleMode, list[NDArray[np.float64]]] = {m: [] for m in SCALE_MODES}
    references: list[NDArray[np.float64]] = []
    used_confidence = False
    compared = [fid for fid in frame_ids if fid in index.depth_paths]
    for frame_id in compared:
        sensor = read_observation(index, frame_id).depth_m
        estimate = raw_depth[frame_id]
        if estimate.shape != sensor.shape:
            estimate = cv2.resize(
                estimate,
                (sensor.shape[1], sensor.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        mask = (sensor > 0) & (estimate > 0) & (estimate <= MAX_DEPTH_M)
        confidence = read_confidence(index, frame_id, shape=sensor.shape)
        if confidence is not None:
            mask &= confidence >= 2
            used_confidence = True
        reference = sensor[mask]
        references.append(reference)
        for mode in SCALE_MODES:
            scale = scales[mode][frame_id]
            errors[mode].append(np.abs(estimate[mask] * scale - reference))
    reference_all = np.concatenate(references) if references else np.zeros(0)
    return {
        "status": "measured",
        "frames_compared": len(compared),
        "note": "Estimated depth vs the capture's own sensor depth, same frame IDs,"
        " estimate resized to the sensor raster.",
        "sensor_pixels": "confidence == 2 and depth > 0"
        if used_confidence
        else "depth > 0",
        "by_scale_mode": {
            mode: _summary_json(
                summarize_errors(np.concatenate(errors[mode]), reference_all)
                if errors[mode]
                else None
            )
            for mode in SCALE_MODES
        },
    }


def _fit_json(fit: ScaleFit | None) -> dict[str, object] | None:
    if fit is None:
        return None
    return {
        "scale": round(fit.scale, 5),
        "samples": fit.samples,
        "log_ratio_mad": round(fit.log_ratio_mad, 5),
        "median_abs_residual_cm": round(fit.median_abs_residual_m * 100, 2),
        "p90_abs_residual_cm": round(fit.p90_abs_residual_m * 100, 2),
        "median_relative_residual": round(fit.median_relative_residual, 4),
    }


def _summary_json(summary: DepthErrorSummary | None) -> dict[str, object]:
    if summary is None:
        return {"pixels": 0}
    values = asdict(summary)
    return {
        "pixels": values["pixels"],
        "median_abs_cm": round(summary.median_abs_m * 100, 2),
        "p90_abs_cm": round(summary.p90_abs_m * 100, 2),
        "median_relative": round(summary.median_relative, 4),
    }
