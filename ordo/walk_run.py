"""`ordo sfm`: frames → joint fisheye SfM → scale → stereo dense map → outputs.

Stages persist their evidence under `<output>/work/` and are reused when it
is present and was made with the same settings: `frames_<walk>.json` (after
all images are written), `joint.db` with `joint.db.report.json` (after
matching), `sparse/summary.json` (after mapping). Delete a stage's evidence
to redo it. Raw frames under `work/images` are unredacted and must stay
local; dataset-facing images are only ever written blurred.
"""

import json
import math
import os
import platform
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pycolmap
from numpy.typing import NDArray

from ordo.floor import fit_floor
from ordo.fusion import VoxelAccumulator, VoxelCloud
from ordo.ledger import JsonValue
from ordo.redaction import PersonDetector, blur_people, person_mask
from ordo.topdown import plan_basis
from ordo.walk_frames import Layout, ViewName, extract_walk_frames, views_for
from ordo.walk_geometry import (
    UNKNOWN_SCALE,
    Scale,
    StereoExtrinsics,
    declared_up_from_cameras,
    fit_scale_free_floor,
    scale_from_baseline,
    scale_from_length,
    stereo_extrinsics,
)
from ordo.walk_outputs import TrajectoryRow, cloud_from_points, units_suffix, write_map
from ordo.walk_sfm import (
    FisheyeCamera,
    MatchPlan,
    StereoPair,
    build_database,
    camera_to_world,
    filter_outlier_points,
    map_incremental,
    per_image_reprojection_px,
    refine_with_rigs,
)
from ordo.walk_stereo import (
    FisheyeIntrinsics,
    check_rectified_rows,
    rectify_fisheye_rig,
    rectify_pair,
    stereo_depth_points,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class WalkInput:
    """One walk video. `name` is also its image prefix and output directory."""

    name: str
    video: Path
    layout: Layout


@dataclass(frozen=True, slots=True, kw_only=True)
class KnownLength:
    """A tape-measured length between two points given in joint SfM coordinates."""

    start: tuple[float, float, float]
    end: tuple[float, float, float]
    length_m: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SfmOptions:
    """Pipeline settings. Lengths without `_m` are in SfM units."""

    vocab_tree: Path
    person_model: Path | None = None
    rate_hz: float = 3.0
    assumed_hfov_deg: float = 150.0
    max_features: int = 4096
    match_plan: MatchPlan = field(default_factory=MatchPlan)
    baseline_m: float | None = None
    baseline_walk: str | None = None
    known_length: KnownLength | None = None
    dense_stride: int = 2
    min_disparity_px: float = 3.0
    voxel_fraction_of_baseline: float = 0.2
    min_view_support: int = 2
    write_blurred_frames: bool = False
    rig_refine: bool = True


def run_sfm(
    walks: Sequence[WalkInput], *, output: Path, options: SfmOptions
) -> dict[str, JsonValue]:
    """Reconstruct all walks jointly and write per-walk and joint maps.

    Returns the joint report. Raises ValueError for invalid inputs,
    SfmError/VideoError for failed stages and OSError for I/O failures.
    """
    _validate(walks, options)
    started = time.perf_counter()
    work = output / "work"
    images = work / "images"
    stage_s: dict[str, JsonValue] = {}

    t = time.perf_counter()
    frames = {
        w.name: _frames_stage(w, images=images, work=work, options=options)
        for w in walks
    }
    stage_s["frames"] = time.perf_counter() - t

    t = time.perf_counter()
    matching = _matching_stage(walks, frames, images=images, work=work, options=options)
    stage_s["features_and_matching_this_run"] = time.perf_counter() - t

    t = time.perf_counter()
    models, mapping_s = _mapping_stage(work=work, images=images)
    stage_s["mapping_this_run"] = time.perf_counter() - t
    joint = models[0]
    reprojection = per_image_reprojection_px(joint)
    registered = {joint.image(i).name: i for i in joint.reg_image_ids()}

    unconstrained = _all_extrinsics(joint, registered, walks, frames)
    extrinsics = unconstrained
    rig_report: dict[str, JsonValue] = {"status": "not run"}
    if options.rig_refine and unconstrained:
        t = time.perf_counter()
        stereo = [
            StereoPair(left=prefixes(w)["left"], right=prefixes(w)["right"])
            for w in walks
            if w.name in unconstrained
        ]
        try:
            joint = _rig_stage(joint, work=work, stereo=stereo)
        except (RuntimeError, ValueError) as exc:
            rig_report = {
                "status": "failed; unconstrained model used",
                "error": str(exc),
            }
        else:
            reprojection = per_image_reprojection_px(joint)
            registered = {joint.image(i).name: i for i in joint.reg_image_ids()}
            extrinsics = _all_extrinsics(joint, registered, walks, frames)
            rig_report = {
                "status": "refined",
                "method": (
                    "pycolmap.apply_rig_config with sensor_from_rig initialised from the "
                    "unconstrained model (left = reference sensor), then one global bundle "
                    "adjustment refining rig extrinsics, poses, points and intrinsics"
                ),
                "registered_images": joint.num_reg_images(),
                "mean_reprojection_error_px": joint.compute_mean_reprojection_error(),
            }
        stage_s["rig_refinement_this_run"] = time.perf_counter() - t
    scale = _scale(options, extrinsics)

    t = time.perf_counter()
    detector = PersonDetector(options.person_model) if options.person_model else None
    baselines = [e.baseline_sfm for e in extrinsics.values()]
    voxel = options.voxel_fraction_of_baseline * (
        float(np.median(baselines)) if baselines else _sparse_spacing(joint)
    )
    joint_dense = VoxelAccumulator(voxel_size_m=voxel)
    dense: dict[str, tuple[VoxelCloud, dict[str, JsonValue]]] = {}
    for walk in walks:
        if walk.name in extrinsics:
            dense[walk.name] = _dense_stage(
                joint,
                registered,
                walk,
                frames[walk.name],
                extrinsics[walk.name],
                images=images,
                voxel=voxel,
                detector=detector,
                joint_accumulator=joint_dense,
                options=options,
            )
    stage_s["dense"] = time.perf_counter() - t

    # One output frame for every walk: floor-aligned from the joint model.
    sparse_xyz, sparse_rgb, _ = _sparse_points(joint, prefix=None)
    joint_cloud = _min_support(joint_dense.result(), options.min_view_support)
    floor_points = joint_cloud.xyz_m if len(joint_cloud.xyz_m) > 1000 else sparse_xyz
    poses = [camera_to_world(joint.image(i)) for i in joint.reg_image_ids()]
    centres = np.array([p[:3, 3] for p in poses])
    up = declared_up_from_cameras(poses)
    floor = fit_scale_free_floor(floor_points, centres, declared_up=up)
    basis = plan_basis(
        np.array(floor.normal),
        floor_offset_m=floor.offset if floor.status == "supported" else 0.0,
    )
    rotation = np.array([basis.right, basis.forward, basis.up])
    if floor.status != "supported":
        offset = float(np.percentile(floor_points @ rotation[2], 1))
    else:
        offset = basis.floor_offset_m
    factor = scale.metres_per_unit if scale.metres_per_unit is not None else 1.0
    out_from_sfm = np.eye(4)
    out_from_sfm[:3, :3] = factor * rotation
    out_from_sfm[:3, 3] = -factor * np.array([0.0, 0.0, offset])
    metric = scale.status == "metric"
    camera_height = float(np.median((centres @ rotation[2]) - offset)) * factor
    window = (-0.10, 1.80) if metric else (-0.07 * camera_height, 1.25 * camera_height)
    metric_floor: dict[str, JsonValue] | None = None
    if metric:
        transformed = _apply(out_from_sfm, floor_points)
        fit = fit_floor(
            transformed, _apply(out_from_sfm, centres), declared_up=(0.0, 0.0, 1.0)
        )
        metric_floor = {
            "status": fit.status,
            "method": "ordo.floor.fit_floor on the metric, floor-aligned cloud",
            "floor": None if fit.floor is None else _plain(asdict(fit.floor)),
        }

    common: dict[str, JsonValue] = {
        "units": "metres" if metric else "SfM units (scale unknown)",
        "scale": _plain(asdict(scale)),
        "frame": (
            "floor-aligned output frame: +Z up along the fitted floor normal, floor z = 0; "
            "out = out_from_sfm @ sfm"
        ),
        "out_from_sfm": _rows(out_from_sfm),
        "floor": {
            "scale_free_fit": _plain(asdict(floor)),
            "metric_fit": metric_floor,
            "declared_up_source": "mean image-up (−Y) axis of registered cameras (worn upright)",
        },
        "matching": matching,
        "mapping_runtime_s": mapping_s,
        "options": _plain(
            {
                "rate_hz": options.rate_hz,
                "assumed_hfov_deg": options.assumed_hfov_deg,
                "max_features": options.max_features,
                "match_plan": asdict(options.match_plan),
                "baseline_m": options.baseline_m,
                "baseline_walk": options.baseline_walk,
                "dense_stride": options.dense_stride,
                "min_disparity_px": options.min_disparity_px,
                "voxel_size_sfm": voxel,
                "min_view_support": options.min_view_support,
            }
        ),
        "hardware": _hardware(),
    }
    walk_reports: dict[str, JsonValue] = {}
    all_rows: list[TrajectoryRow] = []
    for walk in walks:
        rows, ledger, summary = _walk_records(
            joint,
            registered,
            reprojection,
            walk,
            frames[walk.name],
            out_from_sfm,
            metric,
        )
        all_rows.extend(rows)
        drift = _drift(walk, frames[walk.name], rows, images=images, metric=metric)
        dense_report: dict[str, JsonValue]
        if walk.name in dense:
            cloud, dense_report = dense[walk.name]
            cloud = _transform_cloud(cloud, out_from_sfm)
            cloud_note = "dense stereo (SGBM on fisheye-rectified pairs), voxel-fused"
        else:
            xyz, rgb, support = _sparse_points(joint, prefix=walk.name + "/")
            cloud = cloud_from_points(
                _apply(out_from_sfm, xyz), rgb, support, voxel_size=voxel * factor
            )
            dense_report = {
                "status": "no stereo; cloud is the SfM sparse points seen by this walk"
            }
            cloud_note = (
                "SfM sparse points observed by this walk (track points, not dense)"
            )
        report: dict[str, JsonValue] = {
            "walk": walk.name,
            "video": walk.video.name,
            "layout": walk.layout,
            **common,
            "frames": summary,
            "stereo_extrinsics": None
            if walk.name not in extrinsics
            else _plain(asdict(extrinsics[walk.name])),
            "stereo_extrinsics_unconstrained": None
            if walk.name not in unconstrained
            else _plain(asdict(unconstrained[walk.name])),
            "rig_refinement": rig_report,
            "split_check": frames[walk.name].get("split_checks", None),
            "dense": dense_report,
            "cloud": _cloud_stats(cloud),
            "trajectory": _trajectory_stats(rows),
            "drift": drift,
            "not_verified": _not_verified(metric),
        }
        if options.write_blurred_frames and detector is not None:
            report["blurred_frames"] = _write_blurred_frames(
                walk,
                frames[walk.name],
                images=images,
                output=output / walk.name,
                detector=detector,
            )
        write_map(
            output / walk.name,
            title=f"{walk.name} ({walk.video.name})",
            metric=metric,
            cloud=cloud,
            cloud_comment=f"ordo sfm {walk.name}: {cloud_note}; units {units_suffix(metric)}",
            trajectory=rows,
            ledger=ledger,
            report=report,
            plan_height_window=window,
        )
        walk_reports[walk.name] = {
            "frames": summary,
            "drift": drift,
            "cloud": _cloud_stats(cloud),
            "dense": dense_report,
        }

    if len(joint_cloud.xyz_m):
        joint_out = _transform_cloud(joint_cloud, out_from_sfm)
        joint_note = "dense stereo of all stereo walks, voxel-fused in one frame"
    else:
        joint_out = cloud_from_points(
            _apply(out_from_sfm, sparse_xyz),
            sparse_rgb,
            np.ones(len(sparse_xyz), np.int64),
            voxel_size=voxel * factor,
        )
        joint_note = "SfM sparse points"
    joint_report: dict[str, JsonValue] = {
        "walk": "joint",
        **common,
        "models": [
            {
                "registered_images": m.num_reg_images(),
                "points": m.num_points3D(),
                "mean_reprojection_error_px": m.compute_mean_reprojection_error(),
            }
            for m in models[:5]
        ],
        "joint_model": {
            "registered_images": joint.num_reg_images(),
            "points": joint.num_points3D(),
            "mean_reprojection_error_px": joint.compute_mean_reprojection_error(),
            "mean_track_length": joint.compute_mean_track_length(),
            "cameras": _camera_report(joint),
        },
        "walks": walk_reports,
        "stereo_extrinsics": {k: _plain(asdict(v)) for k, v in extrinsics.items()},
        "stereo_extrinsics_unconstrained": {
            k: _plain(asdict(v)) for k, v in unconstrained.items()
        },
        "rig_refinement": rig_report,
        "stereo_baseline_ratio": _baseline_ratio(extrinsics),
        "cloud": _cloud_stats(joint_out),
        "stage_runtime_s": stage_s,
        "runtime_s": time.perf_counter() - started,
        "not_verified": _not_verified(metric),
    }
    write_map(
        output / "joint",
        title="joint (all walks)",
        metric=metric,
        cloud=joint_out,
        cloud_comment=f"ordo sfm joint: {joint_note}; units {units_suffix(metric)}",
        trajectory=all_rows,
        ledger={
            "walks": [w.name for w in walks],
            "note": "per-frame records are in each walk's ledger.json; same output frame",
            "out_from_sfm": _rows(out_from_sfm),
        },
        report=joint_report,
        plan_height_window=window,
    )
    return joint_report


def prefixes(walk: WalkInput) -> dict[ViewName, str]:
    """Image prefix per view: `<walk>` for mono, `<walk>/<left|right>` for SBS."""
    if walk.layout == "mono":
        return {"mono": walk.name}
    return {"left": f"{walk.name}/left", "right": f"{walk.name}/right"}


def _validate(walks: Sequence[WalkInput], options: SfmOptions) -> None:
    names = [w.name for w in walks]
    if not walks or len(set(names)) != len(names):
        raise ValueError("walk names must be given and unique")
    for walk in walks:
        if not walk.name.isidentifier():
            raise ValueError(f"walk name {walk.name!r} must be an identifier")
        if not walk.video.is_file():
            raise ValueError(f"{walk.video}: video not found")
    if not options.vocab_tree.is_file():
        raise ValueError(f"{options.vocab_tree}: vocabulary tree not found")
    if options.baseline_m is not None:
        sbs = [w.name for w in walks if w.layout == "sbs"]
        target = options.baseline_walk or (sbs[0] if sbs else None)
        if target not in sbs:
            raise ValueError("--baseline-m needs a stereo walk (--baseline-walk)")
    if options.baseline_m is not None and options.known_length is not None:
        raise ValueError("give either a baseline or a known length, not both")


def _frames_stage(
    walk: WalkInput, *, images: Path, work: Path, options: SfmOptions
) -> dict[str, JsonValue]:
    manifest = work / f"frames_{walk.name}.json"
    if manifest.is_file():
        loaded = _load_object(manifest)
        if loaded.get("rate_hz") == options.rate_hz and loaded.get("video") == str(
            walk.video
        ):
            return loaded
    dirs: dict[ViewName, Path] = {
        view: images / prefix for view, prefix in prefixes(walk).items()
    }
    result = extract_walk_frames(
        walk.video, layout=walk.layout, rate_hz=options.rate_hz, image_dirs=dirs
    )
    value: dict[str, JsonValue] = {
        "video": str(walk.video),
        "layout": walk.layout,
        "rate_hz": options.rate_hz,
        "source_frames": result.source_frames,
        "source_size_px": list(result.source_size_px),
        "view_size_px": list(result.view_size_px),
        "frames": [
            {
                "frame_index": f.frame_index,
                "timestamp_s": f.timestamp_s,
                "requested_s": f.requested_s,
            }
            for f in result.frames
        ],
        "split_checks": [_plain(asdict(c)) for c in result.split_checks]
        if walk.layout == "sbs"
        else None,
    }
    if walk.layout == "sbs":
        checks = result.split_checks
        value["split_check_summary"] = {
            "checked": len(checks),
            "consistent": sum(1 for c in checks if c.consistent),
            "median_dy_px": _median([c.median_dy_px for c in checks]),
            "median_positive_disparity_fraction": _median(
                [c.positive_disparity_fraction for c in checks]
            ),
        }
    work.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(value, indent=1), encoding="utf-8")
    return value


def _frame_list(frames: dict[str, JsonValue]) -> list[tuple[int, float]]:
    raw = frames["frames"]
    assert isinstance(raw, list)
    result: list[tuple[int, float]] = []
    for item in raw:
        assert isinstance(item, dict)
        index, ts = item["frame_index"], item["timestamp_s"]
        assert isinstance(index, int) and isinstance(ts, float | int)
        result.append((index, float(ts)))
    return result


def _image_name(prefix: str, frame_index: int) -> str:
    return f"{prefix}/f{frame_index:06d}.jpg"


def _matching_stage(
    walks: Sequence[WalkInput],
    frames: dict[str, dict[str, JsonValue]],
    *,
    images: Path,
    work: Path,
    options: SfmOptions,
) -> dict[str, JsonValue]:
    database = work / "joint.db"
    report_path = work / "joint.db.report.json"
    if database.is_file() and report_path.is_file():
        return _load_object(report_path)
    if database.exists():
        database.unlink()  # incomplete earlier attempt: no report was written
    cameras: list[FisheyeCamera] = []
    sequences: dict[str, Sequence[str]] = {}
    stereo: list[StereoPair] = []
    for walk in walks:
        size = frames[walk.name]["view_size_px"]
        assert isinstance(size, list)
        width, height = size
        assert isinstance(width, int) and isinstance(height, int)
        views = prefixes(walk)
        for prefix in views.values():
            cameras.append(
                FisheyeCamera(
                    prefix=prefix,
                    width=width,
                    height=height,
                    assumed_hfov_deg=options.assumed_hfov_deg,
                )
            )
            sequences[prefix] = [
                _image_name(prefix, i) for i, _ in _frame_list(frames[walk.name])
            ]
        if walk.layout == "sbs":
            stereo.append(StereoPair(left=views["left"], right=views["right"]))
    report = build_database(
        database,
        image_root=images,
        cameras=cameras,
        sequences=sequences,
        stereo=stereo,
        vocab_tree=options.vocab_tree,
        plan=options.match_plan,
        max_features=options.max_features,
    )
    value = _plain(asdict(report))
    assert isinstance(value, dict)
    report_path.write_text(json.dumps(value), encoding="utf-8")
    return value


def _mapping_stage(
    *, work: Path, images: Path
) -> tuple[list[pycolmap.Reconstruction], float]:
    sparse = work / "sparse"
    summary = sparse / "summary.json"
    if summary.is_file():
        loaded = _load_object(summary)
        count = loaded.get("models")
        runtime = loaded.get("runtime_s")
        assert isinstance(count, int) and isinstance(runtime, float | int)
        return [
            pycolmap.Reconstruction(str(sparse / f"model{i}")) for i in range(count)
        ], float(runtime)
    started = time.perf_counter()
    models = map_incremental(
        work / "joint.db", image_root=images, output=sparse / "raw"
    )
    runtime = time.perf_counter() - started
    for i, model in enumerate(models):
        (sparse / f"model{i}").mkdir(parents=True, exist_ok=True)
        model.write(str(sparse / f"model{i}"))  # pyright: ignore[reportUnknownMemberType]
    summary.write_text(
        json.dumps({"models": len(models), "runtime_s": runtime}), encoding="utf-8"
    )
    return models, runtime


def _all_extrinsics(
    model: pycolmap.Reconstruction,
    registered: dict[str, int],
    walks: Sequence[WalkInput],
    frames: dict[str, dict[str, JsonValue]],
) -> dict[str, StereoExtrinsics]:
    result: dict[str, StereoExtrinsics] = {}
    for walk in walks:
        if walk.layout == "sbs":
            pairs = _stereo_pose_pairs(model, registered, walk, frames[walk.name])
            if len(pairs) >= 2:
                result[walk.name] = stereo_extrinsics(pairs)
    return result


def _rig_stage(
    model: pycolmap.Reconstruction, *, work: Path, stereo: list[StereoPair]
) -> pycolmap.Reconstruction:
    target = work / "sparse_rig"
    if (target / "done.json").is_file():
        cached = pycolmap.Reconstruction(str(target))
        filter_outlier_points(cached)  # idempotent; older caches predate it
        return cached
    copy = work / "rig.db"
    shutil.copyfile(work / "joint.db", copy)
    refined = refine_with_rigs(model, database=copy, stereo=stereo)
    target.mkdir(parents=True, exist_ok=True)
    refined.write(str(target))  # pyright: ignore[reportUnknownMemberType]
    (target / "done.json").write_text("{}", encoding="utf-8")
    return refined


def _stereo_pose_pairs(
    model: pycolmap.Reconstruction,
    registered: dict[str, int],
    walk: WalkInput,
    frames: dict[str, JsonValue],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    views = prefixes(walk)
    pairs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for index, _ in _frame_list(frames):
        left = registered.get(_image_name(views["left"], index))
        right = registered.get(_image_name(views["right"], index))
        if left is not None and right is not None:
            pairs.append(
                (
                    camera_to_world(model.image(left)),
                    camera_to_world(model.image(right)),
                )
            )
    return pairs


def _scale(options: SfmOptions, extrinsics: dict[str, StereoExtrinsics]) -> Scale:
    if options.baseline_m is not None:
        target = options.baseline_walk or next(iter(extrinsics), None)
        if target is None or target not in extrinsics:
            raise ValueError(f"no reconstructed stereo baseline for walk {target!r}")
        return scale_from_baseline(
            baseline_sfm=extrinsics[target].baseline_sfm, baseline_m=options.baseline_m
        )
    if options.known_length is not None:
        known = options.known_length
        return scale_from_length(known.start, known.end, length_m=known.length_m)
    return UNKNOWN_SCALE


def _intrinsics(model: pycolmap.Reconstruction, image_id: int) -> FisheyeIntrinsics:
    camera = model.camera(model.image(image_id).camera_id)
    params = np.asarray(camera.params, dtype=np.float64)
    return FisheyeIntrinsics.from_colmap(params, (camera.width, camera.height))


def _dense_stage(
    model: pycolmap.Reconstruction,
    registered: dict[str, int],
    walk: WalkInput,
    frames: dict[str, JsonValue],
    extrinsics: StereoExtrinsics,
    *,
    images: Path,
    voxel: float,
    detector: PersonDetector | None,
    joint_accumulator: VoxelAccumulator,
    options: SfmOptions,
) -> tuple[VoxelCloud, dict[str, JsonValue]]:
    """Fuse SGBM depth of every `dense_stride`-th frame with both views posed."""
    views = prefixes(walk)
    usable = [
        (index, registered[_image_name(views["left"], index)])
        for index, _ in _frame_list(frames)
        if _image_name(views["left"], index) in registered
        and _image_name(views["right"], index) in registered
    ][:: options.dense_stride]
    if not usable:
        return (
            VoxelAccumulator(voxel_size_m=voxel).result(),
            {"status": "no frame with both views registered"},
        )
    left_id = usable[0][1]
    right_id = registered[_image_name(views["right"], usable[0][0])]
    left_k, right_k = _intrinsics(model, left_id), _intrinsics(model, right_id)
    rig = rectify_fisheye_rig(
        left_k,
        right_k,
        right_from_left=extrinsics.right_from_left,
        output_size=left_k.size,
    )
    accumulator = VoxelAccumulator(voxel_size_m=voxel)
    row_checks: list[float] = []
    people_pixels = 0
    points_total = 0
    for n, (index, image_id) in enumerate(usable):
        left = _read_rgb(images / _image_name(views["left"], index))
        right = _read_rgb(images / _image_name(views["right"], index))
        left_rect, right_rect = rectify_pair(left, right, rig)
        if n % 5 == 0:
            row_checks.append(
                check_rectified_rows(left_rect, right_rect).median_abs_dy_px
            )
        exclude = None
        if detector is not None:
            exclude = person_mask(left_rect.shape[:2], detector.detect(left_rect))
            people_pixels += int(np.count_nonzero(exclude))
        points = stereo_depth_points(
            left_rect,
            right_rect,
            rig,
            min_disparity_px=options.min_disparity_px,
            exclude=exclude,
        )
        world = _apply(camera_to_world(model.image(image_id)), points.xyz)
        points_total += len(world)
        accumulator.add_frame(world, rgb=points.rgb)
        joint_accumulator.add_frame(world, rgb=points.rgb)
    raw = accumulator.result()
    cloud = _min_support(raw, options.min_view_support)
    finite = [v for v in row_checks if math.isfinite(v)]
    return cloud, {
        "status": "fused",
        "method": (
            "cv2.fisheye.stereoRectify with SfM-refined intrinsics and the median "
            "per-frame L->R pose; StereoSGBM (3-way, block 5, 96 disparities, "
            "LR check 1 px); voxel fusion with SfM poses of the left view"
        ),
        "frames_fused": len(usable),
        "rectified_size_px": list(rig.size),
        "rectified_focal_px": rig.focal_px,
        "baseline_sfm": rig.baseline,
        "min_disparity_px": options.min_disparity_px,
        "max_range_sfm": rig.focal_px * rig.baseline / options.min_disparity_px,
        "points_back_projected": points_total,
        "voxels_before_support_filter": len(raw.xyz_m),
        "voxels": len(cloud.xyz_m),
        "people_masked": detector is not None,
        "people_pixels_excluded": people_pixels,
        "rectified_row_check": {
            "frames": len(finite),
            "median_abs_dy_px_median": _median(finite),
            "median_abs_dy_px_p90": float(np.percentile(finite, 90))
            if finite
            else None,
        },
    }


def _walk_records(
    model: pycolmap.Reconstruction,
    registered: dict[str, int],
    reprojection: dict[str, tuple[float, int]],
    walk: WalkInput,
    frames: dict[str, JsonValue],
    out_from_sfm: NDArray[np.float64],
    metric: bool,
) -> tuple[list[TrajectoryRow], dict[str, JsonValue], dict[str, JsonValue]]:
    views = prefixes(walk)
    reference: ViewName = "mono" if walk.layout == "mono" else "left"
    factor = float(np.cbrt(np.linalg.det(out_from_sfm[:3, :3])))
    rows: list[TrajectoryRow] = []
    records: list[JsonValue] = []
    per_view: dict[str, dict[str, JsonValue]] = {}
    for view in views_for(walk.layout):
        per_view[view] = {"sampled": 0, "registered": 0}
    errors: dict[str, list[float]] = {v: [] for v in views}
    for index, timestamp in _frame_list(frames):
        record: dict[str, JsonValue] = {"frame_id": index, "timestamp_s": timestamp}
        view_records: dict[str, JsonValue] = {}
        for view, prefix in views.items():
            name = _image_name(prefix, index)
            counts = per_view[view]
            counts["sampled"] = _int(counts["sampled"]) + 1
            image_id = registered.get(name)
            if image_id is None:
                view_records[view] = {
                    "image": name,
                    "pose": None,
                    "pose_missing_reason": "not registered in the joint SfM model",
                }
                continue
            counts["registered"] = _int(counts["registered"]) + 1
            pose = out_from_sfm @ camera_to_world(model.image(image_id))
            pose[:3, :3] /= factor  # keep a pure rotation after scaling
            error, observations = reprojection.get(name, (float("nan"), 0))
            if math.isfinite(error):
                errors[view].append(error)
            view_records[view] = {
                "image": name,
                "camera_id": model.image(image_id).camera_id,
                "pose": {"camera_to_world": _rows(pose)},
                "mean_reprojection_error_px": error if math.isfinite(error) else None,
                "observations": observations,
            }
            if view == reference:
                rows.append(
                    TrajectoryRow(
                        walk=walk.name,
                        frame_id=index,
                        timestamp_s=timestamp,
                        position=(
                            float(pose[0, 3]),
                            float(pose[1, 3]),
                            float(pose[2, 3]),
                        ),
                    )
                )
        record["views"] = view_records
        records.append(record)
    for view, counts in per_view.items():
        sampled, reg = _int(counts["sampled"]), _int(counts["registered"])
        counts["registration_rate"] = reg / sampled if sampled else 0.0
        counts["mean_reprojection_error_px"] = (
            float(np.mean(errors[view])) if errors[view] else None
        )
    cameras: dict[str, JsonValue] = {}
    for view, prefix in views.items():
        ids = [registered[n] for n in registered if n.startswith(prefix + "/f")]
        if ids:
            camera = model.camera(model.image(ids[0]).camera_id)
            cameras[view] = {
                "model": camera.model_name,
                "size_px": [camera.width, camera.height],
                "params": [float(v) for v in camera.params],
                "params_order": "fx, fy, cx, cy, k1, k2, k3, k4 (OpenCV fisheye)",
            }
    unit = units_suffix(metric)
    ledger: dict[str, JsonValue] = {
        "transform": "camera_to_world, row-major 4x4, column vectors (world = T @ camera)",
        "camera_axes": "optical: +X right, +Y down, +Z forward",
        "world": f"floor-aligned output frame, +Z up, floor z = 0, units {unit}",
        "intrinsics": cameras,
        "summary": {
            "frames": len(records),
            "views": _plain(per_view),
            "reference_view": reference,
            "longest_missing_pose_run_frames": _longest_gap(records, reference),
        },
        "frames": records,
    }
    return rows, ledger, _plain_dict(per_view)


def _drift(
    walk: WalkInput,
    frames: dict[str, JsonValue],
    rows: list[TrajectoryRow],
    *,
    images: Path,
    metric: bool,
) -> dict[str, JsonValue]:
    """Start vs end pose gap, with a visual check that the walk returns to its start."""
    if len(rows) < 2:
        return {"status": "fewer than two posed frames"}
    prefix = prefixes(walk)["mono" if walk.layout == "mono" else "left"]
    order = [i for i, _ in _frame_list(frames)]
    first = order[0]
    tail = order[int(0.85 * len(order)) :]
    sift = cv2.SIFT.create(nfeatures=4000)
    _, first_desc, first_kp = _sift(sift, images / _image_name(prefix, first))
    best: tuple[int, int] = (-1, 0)
    for index in tail:
        _, desc, kp = _sift(sift, images / _image_name(prefix, index))
        inliers = _verified_matches(first_kp, first_desc, kp, desc)
        if inliers > best[1]:
            best = (index, inliers)
    by_frame = {r.frame_id: np.array(r.position) for r in rows}
    start = rows[0]
    end = rows[-1]
    unit = units_suffix(metric)
    result: dict[str, JsonValue] = {
        f"start_end_gap_{unit}": float(
            np.linalg.norm(np.array(end.position) - start.position)
        ),
        "start_frame": start.frame_id,
        "end_frame": end.frame_id,
        "path_length": _path_length(rows),
        "visual_return_check": {
            "method": (
                "SIFT + ratio test + fundamental-matrix RANSAC between the first sampled "
                "frame and each frame in the last 15% of the walk"
            ),
            "best_frame": best[0],
            "best_inliers": best[1],
            "verified": best[1] >= 60,
            "threshold_inliers": 60,
        },
    }
    if best[1] >= 60 and best[0] in by_frame and first in by_frame:
        gap = float(np.linalg.norm(by_frame[best[0]] - by_frame[first]))
        result[f"return_gap_{unit}"] = gap
        result["return_gap_relative_to_path"] = gap / max(_path_length(rows), 1e-12)
        result["interpretation"] = (
            "the walk visibly returns to its start; the gap mixes drift with the true "
            "offset between the two viewpoints, so it is an upper bound on drift"
        )
    else:
        result["interpretation"] = (
            "no visual return to the start was verified, so the start-end gap is not a "
            "loop-closure drift measurement"
        )
    return result


def _sift(
    sift: cv2.SIFT, path: Path
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float64]]:
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise OSError(f"{path}: cannot read image")
    keypoints, descriptors = sift.detectAndCompute(grey, None)
    points = np.array([k.pt for k in keypoints], dtype=np.float64).reshape(-1, 2)
    desc = np.asarray(descriptors if keypoints else np.zeros((0, 128)), np.float32)
    return np.asarray(grey, np.uint8), desc, points


def _verified_matches(
    kp_a: NDArray[np.float64],
    desc_a: NDArray[np.float32],
    kp_b: NDArray[np.float64],
    desc_b: NDArray[np.float32],
) -> int:
    if len(desc_a) < 8 or len(desc_b) < 8:
        return 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 8:
        return 0
    a = kp_a[[m.queryIdx for m in good]]
    b = kp_b[[m.trainIdx for m in good]]
    _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.999)
    # OpenCV returns None (not in its stubs) when RANSAC finds no model.
    if mask is None:  # pyright: ignore[reportUnnecessaryComparison]
        return 0
    return int(np.count_nonzero(mask))


def _write_blurred_frames(
    walk: WalkInput,
    frames: dict[str, JsonValue],
    *,
    images: Path,
    output: Path,
    detector: PersonDetector,
) -> dict[str, JsonValue]:
    """Write the reference view of each sampled frame with people blurred."""
    prefix = prefixes(walk)["mono" if walk.layout == "mono" else "left"]
    target = output / "frames"
    target.mkdir(parents=True, exist_ok=True)
    boxes_total = 0
    written = 0
    for index, _ in _frame_list(frames):
        rgb = _read_rgb(images / _image_name(prefix, index))
        boxes = detector.detect(rgb)
        boxes_total += len(boxes)
        blurred = blur_people(rgb, boxes)
        path = target / f"f{index:06d}.jpg"
        if not cv2.imwrite(str(path), cv2.cvtColor(blurred, cv2.COLOR_RGB2BGR)):
            raise OSError(f"{path}: cannot write blurred frame")
        written += 1
    return {
        "directory": "frames/",
        "view": prefix,
        "written": written,
        "person_boxes_blurred": boxes_total,
        "detector": "YOLOX-S COCO person, score >= 0.25, boxes grown 15%",
        "review": "automatic; not human-reviewed",
    }


def _read_rgb(path: Path) -> NDArray[np.uint8]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"{path}: cannot read image")
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.uint8)


def _sparse_points(
    model: pycolmap.Reconstruction, *, prefix: str | None
) -> tuple[NDArray[np.float64], NDArray[np.uint8], NDArray[np.int64]]:
    """SfM points (optionally only those observed by images under `prefix`)."""
    allowed = (
        None
        if prefix is None
        else {
            i for i in model.reg_image_ids() if model.image(i).name.startswith(prefix)
        }
    )
    xyz: list[NDArray[np.float64]] = []
    rgb: list[NDArray[np.uint8]] = []
    support: list[int] = []
    for point_xyz, colour, ids in _tracks(model):
        seen = len(ids) if allowed is None else len(ids & allowed)
        if seen:
            xyz.append(point_xyz)
            rgb.append(colour)
            support.append(seen)
    if not xyz:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0, np.int64)
    return (
        np.array(xyz),
        np.array(rgb, dtype=np.uint8),
        np.array(support, dtype=np.int64),
    )


def _tracks(
    model: pycolmap.Reconstruction,
) -> list[tuple[NDArray[np.float64], NDArray[np.uint8], set[int]]]:
    """(xyz, colour, observing image ids) per SfM point.

    pycolmap's point map is untyped in its stubs; this is the only place it is read.
    """
    result: list[tuple[NDArray[np.float64], NDArray[np.uint8], set[int]]] = []
    points: dict[int, object] = dict(model.points3D)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    for point in points.values():
        assert isinstance(point, pycolmap.Point3D)
        ids: set[int] = {int(e.image_id) for e in point.track.elements}  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType, reportUnknownVariableType]
        result.append(
            (
                np.asarray(point.xyz, dtype=np.float64),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                np.asarray(point.color, dtype=np.uint8),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                ids,
            )
        )
    return result


def _sparse_spacing(model: pycolmap.Reconstruction) -> float:
    centres = np.array(
        [model.image(i).projection_center() for i in model.reg_image_ids()]
    )
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    return float(np.median(steps)) if len(steps) else 1.0


def _apply(
    transform: NDArray[np.float64], xyz: NDArray[np.float64]
) -> NDArray[np.float64]:
    return xyz @ transform[:3, :3].T + transform[:3, 3]


def _transform_cloud(cloud: VoxelCloud, transform: NDArray[np.float64]) -> VoxelCloud:
    factor = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    xyz = _apply(transform, cloud.xyz_m)
    xyz.setflags(write=False)
    return VoxelCloud(
        voxel_size_m=cloud.voxel_size_m * factor,
        xyz_m=xyz,
        rgb=cloud.rgb,
        view_support=cloud.view_support,
        point_support=cloud.point_support,
    )


def _min_support(cloud: VoxelCloud, minimum: int) -> VoxelCloud:
    keep = cloud.view_support >= minimum
    return VoxelCloud(
        voxel_size_m=cloud.voxel_size_m,
        xyz_m=cloud.xyz_m[keep],
        rgb=None if cloud.rgb is None else cloud.rgb[keep],
        view_support=cloud.view_support[keep],
        point_support=cloud.point_support[keep],
    )


def _cloud_stats(cloud: VoxelCloud) -> dict[str, JsonValue]:
    n = len(cloud.xyz_m)
    return {
        "points": n,
        "voxel_size": cloud.voxel_size_m,
        "coloured": cloud.rgb is not None,
        "view_support_median": float(np.median(cloud.view_support)) if n else None,
        "view_support_p90": float(np.percentile(cloud.view_support, 90)) if n else None,
        "bounds_min": [float(v) for v in cloud.xyz_m.min(axis=0)] if n else None,
        "bounds_max": [float(v) for v in cloud.xyz_m.max(axis=0)] if n else None,
        "gaps": "unobserved space is empty; no interpolation",
    }


def _trajectory_stats(rows: list[TrajectoryRow]) -> dict[str, JsonValue]:
    return {"posed_frames": len(rows), "path_length": _path_length(rows)}


def _path_length(rows: list[TrajectoryRow]) -> float:
    if len(rows) < 2:
        return 0.0
    path = np.array([r.position for r in rows])
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _camera_report(model: pycolmap.Reconstruction) -> list[JsonValue]:
    result: list[JsonValue] = []
    cameras: dict[int, object] = dict(model.cameras)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    for camera_id, camera in cameras.items():
        assert isinstance(camera, pycolmap.Camera)
        ids = [
            i for i in model.reg_image_ids() if model.image(i).camera_id == camera_id
        ]
        prefix = model.image(ids[0]).name.rsplit("/", 1)[0] if ids else None
        result.append(
            {
                "camera_id": camera_id,
                "prefix": prefix,
                "registered_images": len(ids),
                "model": str(camera.model_name),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                "params": [float(v) for v in np.asarray(camera.params)],  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            }
        )
    return result


def _baseline_ratio(extrinsics: dict[str, StereoExtrinsics]) -> JsonValue:
    if len(extrinsics) < 2:
        return None
    names = sorted(extrinsics)
    a, b = extrinsics[names[0]], extrinsics[names[1]]
    ratio: dict[str, JsonValue] = {
        "ratio": a.baseline_sfm / b.baseline_sfm,
        "note": "same SfM units; equals the physical baseline ratio if both are right",
    }
    ratio["walks"] = list[JsonValue](names)
    return ratio


def _longest_gap(records: list[JsonValue], view: str) -> int:
    run = longest = 0
    for record in records:
        assert isinstance(record, dict)
        views = record["views"]
        assert isinstance(views, dict)
        entry = views.get(view)
        posed = isinstance(entry, dict) and entry.get("pose") is not None
        run = 0 if posed else run + 1
        longest = max(longest, run)
    return longest


def _not_verified(metric: bool) -> list[JsonValue]:
    items: list[JsonValue] = [
        "pose accuracy: no ground truth; only reprojection error and stereo consistency",
        "intrinsics: self-calibrated by bundle adjustment from a 150-degree FOV guess",
        "people detection recall: automatic blur/masking is not human-reviewed",
    ]
    if not metric:
        items.insert(
            0, "absolute scale: UNKNOWN until Ordo supplies the stereo baseline"
        )
    else:
        items.insert(
            0, "absolute scale: from the supplied baseline only; no tape checks"
        )
    return items


def _median(values: Sequence[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.median(finite)) if finite else None


def _int(value: JsonValue) -> int:
    assert isinstance(value, int)
    return value


def _rows(matrix: NDArray[np.float64]) -> list[JsonValue]:
    return [[float(v) for v in row] for row in matrix]


def _plain(value: object) -> JsonValue:
    """Convert dataclass dicts with numpy values to JSON (non-finite → null)."""
    if isinstance(value, dict):
        items: dict[str, JsonValue] = {}
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            items[str(key)] = _plain(item)  # pyright: ignore[reportUnknownArgumentType]
        return items
    if isinstance(value, list | tuple):
        sequence = cast(Sequence[object], value)
        return [_plain(v) for v in sequence]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, float | np.floating):
        number = float(value)  # pyright: ignore[reportUnknownArgumentType]
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)  # pyright: ignore[reportUnknownArgumentType]
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")


def _plain_dict(value: object) -> dict[str, JsonValue]:
    plain = _plain(value)
    assert isinstance(plain, dict)
    return plain


def _load_object(path: Path) -> dict[str, JsonValue]:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return _plain_dict(loaded)  # pyright: ignore[reportUnknownArgumentType]


def _hardware() -> dict[str, JsonValue]:
    cpu: str | None = platform.processor() or None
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
        "pycolmap": pycolmap.__version__,
        "gpu_used": False,
        "note": "machine shared with other jobs during the run; runtimes are upper bounds",
    }
