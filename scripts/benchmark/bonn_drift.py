"""Measure drift of RGB-D-only camera poses against Bonn motion capture."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from ordo import bonn

type Floats = NDArray[np.float64]


def align_first_two_seconds(
    estimated: Floats, *, reference: Floats, timestamps_s: Floats, start_s: float
) -> Floats:
    """Apply one SE(3) fit to all poses, using only positions in [start_s, start_s+2].

    Inputs are paired (N,4,4) optical-camera-to-world poses in metres, in the
    same order as the (N,) RGB timestamps in capture-clock seconds. Each
    trajectory has its own world frame. Poses must be finite and rigid. The
    prefix needs at least three non-collinear positions. Returns a new array in
    the reference world frame; no input is modified and no scale is fitted.
    """
    prefix = (timestamps_s >= start_s) & (timestamps_s <= start_s + 2.0)
    source = estimated[prefix, :3, 3]
    target = reference[prefix, :3, 3]
    if len(source) < 3:
        raise ValueError("first two seconds need at least three associated poses")
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    covariance = (source - source_mean).T @ (target - target_mean)
    u, singular, vt = np.linalg.svd(covariance)
    if singular[1] <= singular[0] * 1e-12:
        raise ValueError("first two seconds do not constrain a rigid position fit")
    handedness = np.eye(3)
    handedness[2, 2] = -1.0 if np.linalg.det(vt.T @ u.T) < 0 else 1.0
    rotation = vt.T @ handedness @ u.T
    world_alignment = np.eye(4)
    world_alignment[:3, :3] = rotation
    world_alignment[:3, 3] = target_mean - rotation @ source_mean
    return world_alignment @ estimated


@dataclass(frozen=True, slots=True)
class DriftMetrics:
    """Absolute and consecutive-pair errors over a single connected trajectory."""

    ate_rmse_m: float
    reference_path_m: float
    endpoint_drift_cm: float
    endpoint_drift_pct: float
    rpe_m_per_m: float
    rpe_deg_per_m: float
    reference_gap_m: float
    estimated_gap_m: float


def measure_drift(aligned: Floats, *, reference: Floats) -> DriftMetrics:
    """Score paired finite (N,4,4) optical-camera-to-world poses in metres.

    Inputs are ordered by time in the aligned world frame, with N >= 2 and
    a nonzero reference path. Endpoint drift is the last absolute error.
    RPE is the sum of consecutive relative-pose error magnitudes (translation
    or angle) divided by the sum of reference chord lengths for those same
    pairs. Gaps are straight-line distances between each trajectory's first
    and last positions. Borrows inputs without modifying them.
    """
    absolute_m = np.linalg.norm(aligned[:, :3, 3] - reference[:, :3, 3], axis=1)
    reference_steps = np.linalg.inv(reference[:-1]) @ reference[1:]
    estimated_steps = np.linalg.inv(aligned[:-1]) @ aligned[1:]
    errors = np.linalg.inv(reference_steps) @ estimated_steps
    path_m = float(np.linalg.norm(reference_steps[:, :3, 3], axis=1).sum())
    if path_m <= 0:
        raise ValueError("drift per metre requires a nonzero reference path")
    endpoint_m = float(absolute_m[-1])
    cosine = (np.trace(errors[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    return DriftMetrics(
        ate_rmse_m=float(np.sqrt(np.mean(absolute_m**2))),
        reference_path_m=path_m,
        endpoint_drift_cm=100 * endpoint_m,
        endpoint_drift_pct=100 * endpoint_m / path_m,
        rpe_m_per_m=float(np.linalg.norm(errors[:, :3, 3], axis=1).sum()) / path_m,
        rpe_deg_per_m=float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).sum())
        / path_m,
        reference_gap_m=float(
            np.linalg.norm(reference[-1, :3, 3] - reference[0, :3, 3])
        ),
        estimated_gap_m=float(np.linalg.norm(aligned[-1, :3, 3] - aligned[0, :3, 3])),
    )


def estimate_step(
    source_xyz_m: Floats,
    *,
    target_uv_px: Floats,
    camera_matrix: Floats,
    distortion: Floats | None = None,
) -> Floats | None:
    """Estimate a rigid 4×4 source-to-target optical transform (translation in m).

    Finite (N,3) source points (right, down, forward; z > 0) correspond in
    order to finite (N,2) target image points (u, v) in pixels. The (3,3)
    target intrinsics and optional OpenCV distortion coefficients describe
    those pixels. Returns a new transform, or None without enough robust
    correspondences. No inputs are modified.
    """
    if (
        source_xyz_m.ndim != 2
        or source_xyz_m.shape[1] != 3
        or target_uv_px.shape != (len(source_xyz_m), 2)
        or not np.isfinite(source_xyz_m).all()
        or not np.isfinite(target_uv_px).all()
        or np.any(source_xyz_m[:, 2] <= 0)
    ):
        raise ValueError(
            "PnP needs paired finite (N,3) positive-depth and (N,2) pixels"
        )
    min_inliers = 12
    if len(source_xyz_m) < min_inliers:
        return None
    ok, _, _, inliers = cv2.solvePnPRansac(
        np.ascontiguousarray(source_xyz_m),
        np.ascontiguousarray(target_uv_px),
        camera_matrix,
        distortion,
        iterationsCount=150,
        reprojectionError=2.5,
        confidence=0.99,
        flags=cv2.SOLVEPNP_EPNP,
    )
    min_consensus = max(min_inliers, 0.3 * len(source_xyz_m))
    if not ok or len(inliers) < min_consensus:
        return None
    # EPNP's refit can leave the RANSAC consensus on almost-planar views.
    # Start the nonlinear refit at identity, the short-baseline motion prior.
    indices = np.asarray(inliers, dtype=np.intp).ravel()
    xyz, uv = source_xyz_m[indices], target_uv_px[indices]
    ok, rvec, tvec = cv2.solvePnP(
        xyz,
        uv,
        camera_matrix,
        distortion,
        rvec=np.zeros((3, 1)),
        tvec=np.zeros((3, 1)),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    step = np.eye(4)
    step[:3, :3] = rotation
    step[:3, 3] = tvec.reshape(3)
    projected, _ = cv2.projectPoints(xyz, rvec, tvec, camera_matrix, distortion)
    residual_px = np.linalg.norm(projected.reshape(-1, 2) - uv, axis=1)
    positive_depth = xyz @ step[2, :3] + step[2, 3] > 0
    if np.count_nonzero(positive_depth & (residual_px <= 2.5)) < min_consensus:
        return None
    return step


@dataclass(frozen=True, slots=True)
class _Features:
    # Feature arrays are owned by this frame and read-only by convention.
    pixels: Floats
    descriptors: NDArray[np.uint8]
    xyz_m: Floats  # row z = 0 where registered depth is missing/out of range


@dataclass(frozen=True, slots=True)
class _Pose:
    index: int  # zero-based row in the time-sorted RGB list (comments excluded)
    timestamp_s: float
    camera_to_world: Floats


@dataclass(frozen=True, slots=True)
class _Tracking:
    rgb: list[bonn.Stamped]
    poses: list[_Pose]
    missed_rgb: dict[int, str]
    absent_depth: list[int]


def _features(
    sequence: Path,
    pair: bonn.FramePair,
    *,
    orb: cv2.ORB,
    camera: Floats,
    distortion: Floats,
    metres_per_count: float,
) -> _Features:
    rgb_path = sequence / pair.rgb.path
    gray = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != bonn.RASTER[::-1]:
        raise bonn.BonnError(f"{rgb_path}: expected a decodable 640×480 RGB image")
    depth_path = sequence / pair.depth.path
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != gray.shape or depth.dtype != np.uint16:
        raise bonn.BonnError(
            f"{depth_path}: expected a registered 640×480 uint16 depth PNG"
        )
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if not keypoints:
        return _Features(
            np.empty((0, 2)), np.empty((0, 32), dtype=np.uint8), np.empty((0, 3))
        )
    pixels = np.array([point.pt for point in keypoints], dtype=np.float64)
    x, y = np.rint(pixels).astype(np.intp).T
    z_m = depth[y, x].astype(np.float64) * metres_per_count
    z_m[(z_m < 0.2) | (z_m > 8.0)] = 0.0
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), camera, distortion)
    xyz_m = np.column_stack((rays.reshape(-1, 2), np.ones(len(pixels)))) * z_m[:, None]
    return _Features(pixels, np.asarray(descriptors, dtype=np.uint8), xyz_m)


def _match_step(
    source: _Features,
    *,
    target: _Features,
    matcher: cv2.BFMatcher,
    camera: Floats,
    distortion: Floats,
) -> Floats | None:
    if len(source.pixels) < 2 or len(target.pixels) < 2:
        return None

    # Require mutual ratio matches so each image contributes a pixel at most once.
    def ratio_matches(query: _Features, *, train: _Features) -> dict[int, int]:
        return {
            best.queryIdx: best.trainIdx
            for best, second in matcher.knnMatch(
                query.descriptors, train.descriptors, k=2
            )
            if best.distance < 0.75 * second.distance
        }

    reverse = ratio_matches(target, train=source)
    pairs = [
        (i, j)
        for i, j in ratio_matches(source, train=target).items()
        if reverse.get(j) == i and source.xyz_m[i, 2] > 0
    ]
    if not pairs:
        return None
    src, dst = np.array(pairs, dtype=np.intp).T
    return estimate_step(
        source.xyz_m[src],
        target_uv_px=target.pixels[dst],
        camera_matrix=camera,
        distortion=distortion,
    )


def _track(sequence: Path) -> _Tracking:
    rgb = bonn.read_list(sequence / "rgb.txt")
    depth = bonn.read_list(sequence / "depth.txt")
    if not rgb or not depth:
        raise bonn.BonnError(f"{sequence}: empty RGB or depth list")
    rgb_present = {row.timestamp_s for row in rgb if (sequence / row.path).is_file()}
    depth_present = [
        i for i, row in enumerate(depth) if (sequence / row.path).is_file()
    ]
    absent_depth = sorted(set(range(len(depth))) - set(depth_present))
    pairs, _, _ = bonn.associate_depth_to_rgb(
        [depth[i] for i in depth_present],
        [row for row in rgb if row.timestamp_s in rgb_present],
        max_gap_s=0.020,
    )
    by_rgb = {pair.rgb.timestamp_s: pair for pair in pairs}
    k = bonn.INTRINSICS
    camera = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
    distortion = np.array(bonn.DISTORTION)
    metres_per_count = bonn.factor_sensor_to_marker().scale / bonn.DEPTH_COUNTS_PER_M
    orb = cv2.ORB.create(nfeatures=2000)
    matcher = cv2.BFMatcher.create(cv2.NORM_HAMMING)
    poses: list[_Pose] = []
    missed: dict[int, str] = {}
    previous: _Features | None = None
    for i, row in enumerate(rgb):
        pair = by_rgb.get(row.timestamp_s)
        if pair is None:
            missed[i] = (
                "missing_rgb" if row.timestamp_s not in rgb_present else "no_depth_pair"
            )
            continue
        # Retry against the last tracked frame across short gaps only; do not
        # reset the world origin or pretend a disconnected segment is aligned.
        if poses and row.timestamp_s - poses[-1].timestamp_s > 0.12:
            missed[i] = "disconnected"
            continue
        current = _features(
            sequence,
            pair,
            orb=orb,
            camera=camera,
            distortion=distortion,
            metres_per_count=metres_per_count,
        )
        if not np.any(current.xyz_m[:, 2] > 0):
            missed[i] = "no_depth_features"
            continue
        if previous is None:
            camera_to_world = np.eye(4)
        else:
            step = _match_step(
                previous,
                target=current,
                matcher=matcher,
                camera=camera,
                distortion=distortion,
            )
            if step is None:
                missed[i] = "pnp_rejected"
                continue
            camera_to_world = poses[-1].camera_to_world @ np.linalg.inv(step)
        poses.append(_Pose(i, row.timestamp_s, camera_to_world))
        previous = current
    return _Tracking(rgb, poses, missed, absent_depth)


def _nearest_mocap(timestamps_s: Floats, *, mocap_times_s: Floats) -> NDArray[np.intp]:
    right = np.searchsorted(mocap_times_s, timestamps_s)
    earlier = np.maximum(0, right - 1)
    later = np.minimum(len(mocap_times_s) - 1, right)
    return np.asarray(
        np.where(
            np.abs(mocap_times_s[earlier] - timestamps_s)
            <= np.abs(mocap_times_s[later] - timestamps_s),
            earlier,
            later,
        ),
        dtype=np.intp,
    )


def _ranges(indices: Sequence[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], index)
        else:
            ranges.append((index, index))
    return ranges


def _evaluate(sequence: Path, *, output: Path) -> dict[str, object]:
    tracking = _track(sequence)
    # Do not even open groundtruth.txt until the RGB-D trajectory is complete.
    mocap = bonn.read_groundtruth(sequence / "groundtruth.txt")
    mocap_times_s = np.array([pose.timestamp_s for pose in mocap], dtype=np.float64)
    times_s = np.array([pose.timestamp_s for pose in tracking.poses], dtype=np.float64)
    nearest = _nearest_mocap(times_s, mocap_times_s=mocap_times_s)
    matched = np.abs(times_s - mocap_times_s[nearest]) <= 0.020
    missed_gt = [
        pose.index for pose, ok in zip(tracking.poses, matched, strict=True) if not ok
    ]
    selected = [pose for pose, ok in zip(tracking.poses, matched, strict=True) if ok]
    if len(selected) < 3:
        raise bonn.BonnError(
            f"{sequence}: fewer than three mocap-associated RGB-D poses"
        )
    estimated = np.stack([pose.camera_to_world for pose in selected])
    sensor = bonn.factor_sensor_to_marker()
    reference = np.stack(
        [bonn.camera_to_world(mocap[int(i)].matrix, sensor) for i in nearest[matched]]
    )
    start_s = tracking.rgb[0].timestamp_s
    aligned = align_first_two_seconds(
        estimated, reference=reference, timestamps_s=times_s[matched], start_s=start_s
    )
    metrics = measure_drift(aligned, reference=reference)
    # Find the last observed return after leaving the start ball, including
    # the terminal pose if it qualifies, without searching for the best error.
    reference_gaps = np.linalg.norm(reference[:, :3, 3] - reference[0, :3, 3], axis=1)
    departed = np.flatnonzero(reference_gaps > 0.3)
    returned = np.flatnonzero(reference_gaps <= 0.3)
    near_return: dict[str, float | int] | None = None
    if len(departed) and returned[-1] > departed[0]:
        j = int(returned[-1])
        near_return = {
            "rgb_index": selected[j].index,
            "elapsed_s": selected[j].timestamp_s - selected[0].timestamp_s,
            "reference_gap_m": float(reference_gaps[j]),
            "estimated_gap_m": float(
                np.linalg.norm(aligned[j, :3, 3] - aligned[0, :3, 3])
            ),
        }
    report: dict[str, object] = {
        "sequence": str(sequence),
        "rgb_rows": len(tracking.rgb),
        "tracked_poses": len(tracking.poses),
        "associated_poses": len(selected),
        "alignment_poses": int(np.count_nonzero(times_s[matched] <= start_s + 2.0)),
        "first_rgb_index": selected[0].index,
        "last_rgb_index": selected[-1].index,
        "max_mocap_gap_s": float(
            np.abs(times_s[matched] - mocap_times_s[nearest[matched]]).max()
        ),
        "metrics": asdict(metrics),
        "last_return_within_30cm": near_return,
        "untracked_rgb_ranges": {
            reason: _ranges(
                [i for i, why in tracking.missed_rgb.items() if why == reason]
            )
            for reason in sorted(set(tracking.missed_rgb.values()))
        },
        "absent_depth_ranges": _ranges(tracking.absent_depth),
        "unmatched_mocap_rgb_ranges": _ranges(missed_gt),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trajectory.npz",
        tracked_rgb_indices=[pose.index for pose in tracking.poses],
        tracked_rgb_times_s=times_s,
        tracked_camera_to_world=np.stack(
            [pose.camera_to_world for pose in tracking.poses]
        ),
        associated_rgb_indices=[pose.index for pose in selected],
        mocap_times_s=mocap_times_s[nearest[matched]],
        aligned_camera_to_world=aligned,
        reference_camera_to_world=reference,
    )
    (output / "drift.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    """Run the local benchmark and write the summary and trajectory to --output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    try:
        report = _evaluate(args.sequence, output=args.output)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{args.sequence}: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
