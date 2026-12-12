"""Joint fisheye structure-from-motion for worn-camera walks with PyCOLMAP.

Images live under one root as `<camera prefix>/f<frame_index:06d>.jpg`, one
prefix per physical camera (e.g. `mono`, `gs/left`, `gs/right`). Each prefix
gets one shared OPENCV_FISHEYE camera whose intrinsics bundle adjustment
refines. Pairs are explicit: a sequential window inside each camera, left↔right
of the same and neighbouring frames for stereo, and vocabulary-tree retrieval
across everything for loops and cross-walk links. No exhaustive matching.

Poses returned here are COLMAP world-to-camera; `camera_to_world` helpers
invert them. World units are arbitrary SfM units until a scale is applied.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from numpy.typing import NDArray


class SfmError(RuntimeError):
    """A reconstruction stage failed; the message names the stage."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FisheyeCamera:
    """One physical camera: image prefix, raster, and initial focal guess.

    The initial focal length assumes an equidistant fisheye whose horizontal
    field of view is `assumed_hfov_deg`; bundle adjustment refines it.
    """

    prefix: str
    width: int
    height: int
    assumed_hfov_deg: float = 150.0

    def initial_params(self) -> str:
        """OPENCV_FISHEYE parameters fx, fy, cx, cy, k1..k4 as COLMAP text."""
        focal = (self.width / 2) / np.radians(self.assumed_hfov_deg / 2)
        return f"{focal:.3f},{focal:.3f},{self.width / 2:.3f},{self.height / 2:.3f},0,0,0,0"


@dataclass(frozen=True, slots=True, kw_only=True)
class StereoPair:
    """Two camera prefixes captured simultaneously (same frame file names)."""

    left: str
    right: str


@dataclass(frozen=True, slots=True, kw_only=True)
class MatchPlan:
    """Pair generation settings; see `plan_pairs`."""

    sequential_overlap: int = 8
    quadratic_steps: int = 4
    stereo_neighbours: int = 1
    retrieval_images: int = 15
    retrieval_query_stride: int = 2


def plan_pairs(
    sequences: dict[str, Sequence[str]],
    *,
    stereo: Sequence[StereoPair],
    plan: MatchPlan,
) -> list[tuple[str, str]]:
    """Return deduplicated image-name pairs, each ordered (a < b).

    `sequences` maps a camera prefix to its image names in capture order.
    Within a sequence, image i pairs with i+1..i+overlap and with i+2^k·overlap
    for k < quadratic_steps (longer baselines through turns). For each stereo
    pair, left frame i pairs with right frames i-n..i+n, n = stereo_neighbours,
    matched by file name position.
    """
    pairs: set[tuple[str, str]] = set()

    def add(a: str, b: str) -> None:
        if a != b:
            pairs.add((a, b) if a < b else (b, a))

    for names in sequences.values():
        steps = list(range(1, plan.sequential_overlap + 1))
        steps += [
            plan.sequential_overlap * 2**k for k in range(1, plan.quadratic_steps + 1)
        ]
        for i, name in enumerate(names):
            for step in steps:
                if i + step < len(names):
                    add(name, names[i + step])
    for rig in stereo:
        left, right = sequences[rig.left], sequences[rig.right]
        right_by_stem = {Path(n).name: i for i, n in enumerate(right)}
        for name in left:
            j = right_by_stem.get(Path(name).name)
            if j is None:
                continue
            for k in range(j - plan.stereo_neighbours, j + plan.stereo_neighbours + 1):
                if 0 <= k < len(right):
                    add(name, right[k])
    return sorted(pairs)


@dataclass(frozen=True, slots=True, kw_only=True)
class MatchingReport:
    """Database population counts and stage runtimes."""

    images: int
    explicit_pairs: int
    retrieval_queries: int
    verified_pairs: int
    feature_s: float
    explicit_match_s: float
    retrieval_match_s: float


def build_database(
    database: Path,
    *,
    image_root: Path,
    cameras: Sequence[FisheyeCamera],
    sequences: dict[str, Sequence[str]],
    stereo: Sequence[StereoPair],
    vocab_tree: Path,
    plan: MatchPlan,
    mask_root: Path | None = None,
    max_features: int = 4096,
) -> MatchingReport:
    """Extract SIFT per camera, match planned pairs, then retrieval pairs.

    `database` must not exist. `mask_root`, if given, holds
    `<image name>.png` masks; features under zero mask pixels are dropped.
    Raises SfmError on an empty stage.
    """
    if database.exists():
        raise SfmError(f"{database}: database already exists")
    database.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for camera in cameras:
        names = list(sequences[camera.prefix])
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "OPENCV_FISHEYE"
        reader.camera_params = camera.initial_params()
        if mask_root is not None:
            reader.mask_path = str(mask_root)
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.sift.max_num_features = max_features
        # pycolmap types path arguments as bare os.PathLike (unknown generic).
        pycolmap.extract_features(  # pyright: ignore[reportUnknownMemberType]
            database,
            image_root,
            image_names=names,
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader,
            extraction_options=extraction,
            device=pycolmap.Device.cpu,
        )
    feature_s = time.perf_counter() - started
    pairs = plan_pairs(sequences, stereo=stereo, plan=plan)
    pair_file = database.with_suffix(".pairs.txt")
    pair_file.write_text("".join(f"{a} {b}\n" for a, b in pairs), encoding="utf-8")
    started = time.perf_counter()
    imported = pycolmap.ImportedPairingOptions()
    imported.match_list_path = str(pair_file)
    pycolmap.match_image_pairs(  # pyright: ignore[reportUnknownMemberType]
        database, pairing_options=imported, device=pycolmap.Device.cpu
    )
    explicit_s = time.perf_counter() - started
    queries = [
        name
        for names in sequences.values()
        for name in names[:: plan.retrieval_query_stride]
        if not any(name.startswith(rig.right + "/") for rig in stereo)
    ]
    query_file = database.with_suffix(".queries.txt")
    query_file.write_text("".join(f"{q}\n" for q in queries), encoding="utf-8")
    started = time.perf_counter()
    retrieval = pycolmap.VocabTreePairingOptions()
    retrieval.vocab_tree_path = str(vocab_tree)
    retrieval.num_images = plan.retrieval_images
    retrieval.match_list_path = str(query_file)
    pycolmap.match_vocabtree(  # pyright: ignore[reportUnknownMemberType]
        database, pairing_options=retrieval, device=pycolmap.Device.cpu
    )
    retrieval_s = time.perf_counter() - started
    db = pycolmap.Database.open(str(database))  # pyright: ignore[reportUnknownMemberType]
    try:
        images, verified = db.num_images(), db.num_verified_image_pairs()
    finally:
        db.close()
    if images == 0 or verified == 0:
        raise SfmError(f"{database}: matching produced {verified} verified pairs")
    return MatchingReport(
        images=images,
        explicit_pairs=len(pairs),
        retrieval_queries=len(queries),
        verified_pairs=verified,
        feature_s=feature_s,
        explicit_match_s=explicit_s,
        retrieval_match_s=retrieval_s,
    )


def map_incremental(
    database: Path,
    *,
    image_root: Path,
    output: Path,
    image_names: Sequence[str] = (),
    max_runtime_s: float = -1,
) -> list[pycolmap.Reconstruction]:
    """Run COLMAP incremental mapping; models are returned largest first.

    `image_names` restricts mapping to a subset (empty = all). Intrinsics
    (focal and fisheye coefficients) are refined; principal points are kept.
    """
    output.mkdir(parents=True, exist_ok=True)
    options = pycolmap.IncrementalPipelineOptions()
    options.image_names = list(image_names)
    options.max_runtime_seconds = max_runtime_s
    options.ba_refine_principal_point = False
    # Fisheye coefficients start at zero; allow them to grow beyond the
    # pinhole-oriented default bound.
    options.max_extra_param = 5.0
    options.mapper.max_extra_param = 5.0
    # CPU budget: with the default 10% growth trigger, global BA ran ~20 more
    # times on this footage at minutes each. Every 40% growth with capped
    # iterations keeps it bounded; local BA still refines every registration
    # and the final global BA runs to convergence.
    options.ba_global_frames_ratio = 1.4
    options.ba_global_points_ratio = 1.4
    options.ba_global_max_num_iterations = 30
    models = pycolmap.incremental_mapping(  # pyright: ignore[reportUnknownMemberType]
        database, image_root, output, options
    )
    ordered = sorted(models.values(), key=lambda r: r.num_reg_images(), reverse=True)
    if not ordered:
        raise SfmError(f"{database}: incremental mapping registered no model")
    return ordered


def camera_to_world(image: pycolmap.Image) -> NDArray[np.float64]:
    """4×4 camera-to-world (world = T @ camera) for a registered image."""
    world_from_cam = image.cam_from_world().inverse()
    matrix = np.eye(4)
    matrix[:3, :4] = np.asarray(world_from_cam.matrix(), dtype=np.float64)
    return matrix


def per_image_reprojection_px(
    reconstruction: pycolmap.Reconstruction,
) -> dict[str, tuple[float, int]]:
    """Mean reprojection error (px) and observation count per registered image."""
    result: dict[str, tuple[float, int]] = {}
    points = reconstruction.points3D
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(image_id)
        observed = [p for p in image.points2D if p.has_point3D()]
        if not observed:
            result[image.name] = (float("nan"), 0)
            continue
        xyz = np.array([points[p.point3D_id].xyz for p in observed])
        uv = np.array([p.xy for p in observed])
        cam = image.cam_from_world()
        in_cam = (np.asarray(cam.rotation.matrix()) @ xyz.T).T + np.asarray(
            cam.translation
        )
        camera = reconstruction.camera(image.camera_id)
        projected = np.asarray(camera.img_from_cam(in_cam), dtype=np.float64)
        error = np.linalg.norm(projected - uv, axis=1)
        result[image.name] = (float(np.nanmean(error)), len(observed))
    return result


def refine_with_rigs(
    model: pycolmap.Reconstruction,
    *,
    database: Path,
    stereo: Sequence[StereoPair],
) -> pycolmap.Reconstruction:
    """Return a copy of `model` with each stereo pair as a rig, bundle-adjusted.

    COLMAP cannot map a rig whose extrinsics are unknown, so this is the
    documented two-pass route: the unconstrained model supplies initial
    sensor-from-rig poses (left is the reference sensor), frames are grouped
    by identical file names under the two prefixes, and one bundle
    adjustment refines poses, points, intrinsics and the rig extrinsics.
    `database` is modified (rigs and frames rewritten), so pass a copy.
    """
    configs: list[pycolmap.RigConfig] = []
    for pair in stereo:
        left = pycolmap.RigConfigCamera()
        left.ref_sensor = True
        left.image_prefix = pair.left + "/"
        right = pycolmap.RigConfigCamera()
        right.image_prefix = pair.right + "/"
        config = pycolmap.RigConfig()
        config.cameras = [left, right]
        configs.append(config)
    refined = pycolmap.Reconstruction(model)
    db = pycolmap.Database.open(str(database))  # pyright: ignore[reportUnknownMemberType]
    try:
        pycolmap.apply_rig_config(configs, db, refined)
    finally:
        db.close()
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_principal_point = False
    options.refine_sensor_from_rig = True
    options.print_summary = False
    pycolmap.bundle_adjustment(refined, options)
    filter_outlier_points(refined)
    return refined


def filter_outlier_points(model: pycolmap.Reconstruction) -> int:
    """Drop observations with >4 px error, negative depth or <1.5 deg angle.

    These are the incremental mapper's own thresholds. After the rig bundle
    adjustment a handful of points had diverged (mean error ~1e150 px).
    Returns the number of observations removed; mutates `model`.
    """
    return pycolmap.ObservationManager(model).filter_all_points3D(4.0, 1.5)
