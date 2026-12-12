import json
import math
import zlib
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from PIL import Image

from ordo.capture import (
    CameraIntrinsics,
    CameraToWorld,
    CaptureError,
    Matrix3,
    index_capture,
    read_camera_track,
    read_capture,
    read_observation,
)
from ordo.depth_estimation import encode_depth, estimate_capture_depth
from ordo.depth_scale import fit_depth_scale, neighbour_consistency, triangulate_depths
from ordo.multiscan import convert_multiscan

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)


def _project(
    world: NDArray[np.float64], pose: CameraToWorld, k: CameraIntrinsics
) -> NDArray[np.float64]:
    rotation = np.asarray(pose.rotation)
    camera = (world - np.asarray(pose.translation_m)) @ rotation
    return np.column_stack(
        (
            k.fx * camera[:, 0] / camera[:, 2] + k.cx,
            k.fy * camera[:, 1] / camera[:, 2] + k.cy,
        )
    )


def _yaw(degrees: float) -> Matrix3:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


class ScaleFitTests(TestCase):
    def test_recovers_known_scale_from_synthetic_triangulation(self) -> None:
        rng = default_rng(7)
        world = np.column_stack(
            (
                rng.uniform(-1.5, 1.5, 300),
                rng.uniform(-1, 1, 300),
                rng.uniform(2, 6, 300),
            )
        )
        pose_a = CameraToWorld(rotation=IDENTITY, translation_m=(0.0, 0.0, 0.0))
        pose_b = CameraToWorld(rotation=_yaw(-3.0), translation_m=(0.4, 0.05, 0.1))
        result = triangulate_depths(
            _project(world, pose_a, K),
            _project(world, pose_b, K),
            intrinsics=K,
            pose_a=pose_a,
            pose_b=pose_b,
        )
        # Every point has ≥ 3.8° parallax, so none should be rejected.
        self.assertEqual(len(result.index), 300)
        assert_allclose(result.depth_a_m, world[:, 2], rtol=1e-9)

        true_scale = 1.7
        estimated = result.depth_a_m / true_scale
        estimated[:60] *= rng.uniform(0.3, 3.0, 60)  # 20 % gross outliers
        fit = fit_depth_scale(result.depth_a_m, estimated)
        assert fit is not None
        self.assertAlmostEqual(fit.scale, true_scale, places=9)
        self.assertEqual(fit.samples, 300)
        self.assertAlmostEqual(fit.median_abs_residual_m, 0.0, places=9)
        self.assertGreater(fit.p90_abs_residual_m, 0.0)

    def test_rejects_low_parallax_and_too_few_samples(self) -> None:
        world = np.array([[0.0, 0.0, 50.0], [0.2, 0.1, 3.0]])
        pose_a = CameraToWorld(rotation=IDENTITY, translation_m=(0.0, 0.0, 0.0))
        pose_b = CameraToWorld(rotation=IDENTITY, translation_m=(0.1, 0.0, 0.0))
        result = triangulate_depths(
            _project(world, pose_a, K),
            _project(world, pose_b, K),
            intrinsics=K,
            pose_a=pose_a,
            pose_b=pose_b,
        )
        self.assertEqual(result.index.tolist(), [1])  # 0.11° parallax dropped
        self.assertIsNone(fit_depth_scale(np.ones(5), np.ones(5)))

    def test_neighbour_consistency_is_zero_for_a_consistent_plane(self) -> None:
        depth = np.full((48, 64), 3.0)
        k = CameraIntrinsics(fx=50.0, fy=50.0, cx=32.0, cy=24.0)
        pose_a = CameraToWorld(rotation=IDENTITY, translation_m=(0.0, 0.0, 0.0))
        pose_b = CameraToWorld(rotation=IDENTITY, translation_m=(0.3, 0.0, 0.0))
        error, observed = neighbour_consistency(
            depth, depth, intrinsics=k, pose_a=pose_a, pose_b=pose_b
        )
        self.assertGreater(len(error), 0.8 * depth.size)
        assert_allclose(error, 0.0, atol=1e-12)
        assert_allclose(observed, 3.0)
        biased, _ = neighbour_consistency(
            depth, depth * 1.1, intrinsics=k, pose_a=pose_a, pose_b=pose_b
        )
        assert_allclose(biased, 0.3, atol=1e-9)


class EncodeDepthTests(TestCase):
    def test_millimetres_and_confidence(self) -> None:
        depth = np.array([[1.0, 1.0, 1.0, 5.0], [1.0, np.nan, -1.0, 25.0]])
        depth_mm, confidence = encode_depth(depth)
        self.assertEqual(depth_mm.dtype, np.uint16)
        self.assertEqual(depth_mm.tolist(), [[1000, 1000, 1000, 5000], [1000, 0, 0, 0]])
        self.assertEqual(confidence.tolist(), [[2, 2, 1, 1], [2, 0, 0, 0]])


class _ConstantEstimator:
    def __init__(self, depth_m: float) -> None:
        self.depth_m = depth_m
        self.calls = 0

    @property
    def provenance(self) -> Mapping[str, object]:
        return {"model_id": "fake-constant", "weights_sha256": None}

    def estimate_depth_m(
        self, rgb: NDArray[np.uint8], *, width: int, height: int
    ) -> NDArray[np.float32]:
        self.calls += 1
        return np.full((height, width), self.depth_m, dtype=np.float32)


def _write_plane_capture(directory: Path, *, frames: int, video_lag: int = 0) -> None:
    """A camera sliding 0.15 m/frame along +X past a textured wall at Z = 3 m.

    It also bobs ±8 cm vertically and yaws ±1°, so that a time-shifted pose
    sequence is geometrically distinguishable. With ``video_lag`` the video starts that
    many poses late: decoded frame i shows pose i + lag (as in the sample).
    """
    directory.mkdir(parents=True)
    width, height, f, plane_m, step_m = 640, 480, 500.0, 3.0, 0.15
    texels_per_m = 400.0
    rng = default_rng(3)
    texture = cv2.resize(
        rng.integers(0, 256, (100, 400), dtype=np.uint8),
        (4000, 1000),
        interpolation=cv2.INTER_NEAREST,
    )
    texture = cv2.GaussianBlur(texture, (5, 5), 1.0)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height))
    rays = np.stack(((u - 320) / f, (v - 240) / f, np.ones_like(u)), axis=-1)
    writer = cv2.VideoWriter(
        str(directory / "rgb.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), 10, (width, height)
    )
    rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw\n"]
    for index in range(frames):
        x_m, y_m, yaw = (
            step_m * index,
            0.08 * math.sin(1.1 * index),
            math.sin(0.7 * index),
        )
        world_rays = rays @ np.asarray(_yaw(yaw)).T
        reach = plane_m / world_rays[..., 2]
        map_x = (x_m + reach * world_rays[..., 0] + 0.5) * texels_per_m
        map_y = (y_m + reach * world_rays[..., 1] + 1.25) * texels_per_m
        image = cv2.remap(
            texture,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            cv2.INTER_LINEAR,
        )
        if index >= video_lag:
            writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        half = math.radians(yaw) / 2
        rows.append(
            f"{index * 0.1}, {index:06d}, {x_m}, {y_m}, 0,"
            f" 0, {math.sin(half)}, 0, {math.cos(half)}\n"
        )
    writer.release()
    (directory / "odometry.csv").write_text("".join(rows))
    (directory / "camera_matrix.csv").write_text(f"{f},0,320\n0,{f},240\n0,0,1\n")
    (directory / "calibration_size.json").write_text('{"width": 640, "height": 480}')
    (directory / "depth").mkdir()
    for index in range(frames):
        Image.fromarray(np.full((192, 256), 3000, dtype=np.uint16)).save(
            directory / "depth" / f"{index:06d}.png"
        )


class EstimateCaptureDepthTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.capture = self.root / "capture"
        _write_plane_capture(self.capture, frames=7)

    def test_writes_scaled_stray_layout_with_provenance(self) -> None:
        before = sorted(p.name for p in self.capture.rglob("*"))
        estimator = _ConstantEstimator(1.5)  # half the true 3 m
        output = self.root / "estimated"
        report = estimate_capture_depth(
            self.capture, output=output, estimator=estimator, stride=2
        )
        self.assertEqual(estimator.calls, 4)  # frames 0, 2, 4, 6
        self.assertEqual(sorted(p.name for p in self.capture.rglob("*")), before)
        self.assertEqual(
            sorted(p.name for p in output.iterdir()),
            [
                "calibration_size.json",
                "camera_matrix.csv",
                "confidence",
                "depth",
                "depth_provenance.json",
                "odometry.csv",
                "rgb.mp4",
            ],
        )
        self.assertTrue((output / "rgb.mp4").is_symlink())
        provenance = json.loads((output / "depth_provenance.json").read_text())
        self.assertEqual(provenance, json.loads(json.dumps(report)))
        self.assertEqual(provenance["depth_source"], "estimated_monocular")
        self.assertEqual(provenance["frames"]["stride"], 2)
        pairing = provenance["rgb_pairing"]
        self.assertEqual(pairing["offset"], 0)
        self.assertEqual(pairing["encoded_samples"], 7)
        # Seven poses leave no room for vote anchors; the rule still applies.
        self.assertEqual(pairing["cross_check"]["verdict"], "ambiguous", pairing)
        self.assertIn("cpu", provenance["hardware"])
        fit = provenance["scale"]["capture_fit"]
        self.assertAlmostEqual(fit["scale"], 2.0, delta=0.04)
        self.assertGreater(fit["samples"], 50)

        observations = list(read_capture(output))
        self.assertEqual(
            [o.frame_id for o in observations], ["000000", "000002", "000004", "000006"]
        )
        for observation in observations:
            self.assertEqual(observation.depth_m.shape, (192, 256))
            assert_allclose(observation.depth_m, 3.0, atol=0.06)
            assert_allclose(observation.intrinsics.fx, 200.0)
        with Image.open(output / "confidence" / "000002.png") as confidence:
            self.assertEqual(set(np.unique(np.array(confidence)).tolist()), {2})
        consistency = provenance["neighbour_consistency"]
        self.assertLess(consistency["p90_abs_cm"], 6.0)
        comparison = provenance["sensor_depth_comparison"]["by_scale_mode"]
        self.assertAlmostEqual(comparison["none"]["median_abs_cm"], 150.0)
        self.assertLess(comparison["capture"]["median_abs_cm"], 6.0)

    def test_records_votes_agreeing_with_the_pairing_rule(self) -> None:
        capture = self.root / "long"
        _write_plane_capture(capture, frames=18)
        report = estimate_capture_depth(
            capture,
            output=self.root / "out",
            estimator=_ConstantEstimator(1.5),
            stride=4,
        )
        provenance = json.loads(json.dumps(report))
        cross_check = provenance["rgb_pairing"]["cross_check"]
        self.assertEqual(cross_check["vote_winner"], 0, cross_check)
        self.assertEqual(cross_check["verdict"], "agrees")
        self.assertEqual(provenance["frames"]["first"], "000000")

    def test_refuses_video_whose_votes_contradict_the_pairing_rule(self) -> None:
        # Sample k shows pose k + 1, so raw sample k == frame ID k is wrong here.
        capture = self.root / "lagged"
        _write_plane_capture(capture, frames=18, video_lag=1)
        estimator = _ConstantEstimator(1.5)
        with self.assertRaisesRegex(CaptureError, r"ordinal \+ 1, contradicting"):
            estimate_capture_depth(
                capture, output=self.root / "out", estimator=estimator, stride=4
            )
        self.assertEqual(estimator.calls, 0)
        self.assertFalse((self.root / "out").exists())

    def test_refuses_existing_or_nested_output(self) -> None:
        estimator = _ConstantEstimator(3.0)
        (self.root / "taken").mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            estimate_capture_depth(
                self.capture, output=self.root / "taken", estimator=estimator
            )
        with self.assertRaisesRegex(ValueError, "outside the source"):
            estimate_capture_depth(
                self.capture, output=self.capture / "estimated", estimator=estimator
            )
        self.assertEqual(estimator.calls, 0)


class CurrentStrayFormatTests(TestCase):
    def test_reads_odometry_with_per_frame_intrinsics(self) -> None:
        with TemporaryDirectory() as name:
            capture = Path(name)
            (capture / "camera_matrix.csv").write_text(
                "1000,0,960\n0,1000,720\n0,0,1\n"
            )
            (capture / "odometry.csv").write_text(
                "timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy,"
                " distortion_center_x, distortion_center_y\n"
                "1.5, 000000, 1, 2, 3, 0, 0, 0, 1, 1000, 1000, 960, 720, , \n"
            )
            track = read_camera_track(capture)
            pose = track.poses["000000"]
            self.assertEqual(pose.camera_to_world.translation_m, (1.0, 2.0, 3.0))
            self.assertEqual(track.export_format, "per_frame_intrinsics")
            self.assertEqual(track.calibration_size, (1920, 1440))


def _gl_pose(
    yaw_deg: float, translation: tuple[float, float, float]
) -> NDArray[np.float64]:
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(_yaw(yaw_deg))
    pose[:3, 3] = translation
    return pose


class MultiScanConversionTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "scan"
        self.source.mkdir()
        self.stem = "20261212T180000+0000_abc"
        writer = cv2.VideoWriter(
            str(self.source / f"{self.stem}.mp4"),
            cv2.VideoWriter.fourcc(*"mp4v"),
            10,
            (320, 240),
        )
        for value in (40, 80, 120):
            writer.write(np.full((240, 320, 3), value, dtype=np.uint8))
        writer.release()
        self.poses = [
            _gl_pose(0, (0, 0, 0)),
            _gl_pose(30, (1, 0.5, -2)),
            _gl_pose(-10, (2, 0, 0)),
        ]
        # Intrinsics are recorded for a 640×480 CPU image, column-major.
        k_column_major = [600.0, 0, 0, 0, 610.0, 0, 330.0, 250.0, 1]
        lines = [
            json.dumps(
                {
                    "timestamp": 1_000_000_000 + 33_000_000 * index,
                    "transform": pose.flatten(order="F").tolist(),
                    "intrinsics": k_column_major,
                }
            )
            for index, pose in enumerate(self.poses)
        ]
        (self.source / f"{self.stem}.jsonl").write_text("\n".join(lines) + "\n")

    def _write_depth(self, frames: int) -> None:
        depth = b"".join(
            np.full((6, 8), 1000 * (i + 1), dtype="<u2").tobytes()
            for i in range(frames)
        )
        confidence = b"".join(
            np.array(
                [[0, 100, 255, 255, 255, 255, 255, 255]] * 6, dtype=np.uint8
            ).tobytes()
            for _ in range(frames)
        )
        for suffix, payload in (("depth", depth), ("confidence", confidence)):
            raw = zlib.compressobj(wbits=-zlib.MAX_WBITS)
            (self.source / f"{self.stem}.{suffix}.zlib").write_bytes(
                raw.compress(payload) + raw.flush()
            )
        metadata = {
            "streams": [
                {"id": "color_back_1", "resolution": [480, 640]},
                {"id": "depth_back_1", "resolution": [6, 8]},
            ],
            "depth_unit": "mm",
        }
        (self.source / f"{self.stem}.json").write_text(json.dumps(metadata))

    def test_converts_poses_intrinsics_and_depth(self) -> None:
        self._write_depth(frames=2)  # fewer depth frames than video: truncate
        output = self.root / "stray"
        report = convert_multiscan(self.source, output=output)
        self.assertEqual(report["frames_written"], 2)
        observations = list(read_capture(output))
        self.assertEqual([o.frame_id for o in observations], ["000000", "000001"])
        flip = np.diag([1.0, -1.0, -1.0])
        for observation, gl in zip(observations, self.poses, strict=False):
            assert_allclose(
                np.asarray(observation.camera_to_world.rotation),
                gl[:3, :3] @ flip,
                atol=1e-7,
            )
            assert_allclose(
                observation.camera_to_world.translation_m, gl[:3, 3], atol=1e-7
            )
            # 640×480 intrinsics → 320×240 video → 8×6 depth raster.
            assert_allclose(
                (
                    observation.intrinsics.fx,
                    observation.intrinsics.fy,
                    observation.intrinsics.cx,
                    observation.intrinsics.cy,
                ),
                (7.5, 7.625, 4.125, 3.125),
            )
        assert_allclose(observations[1].depth_m, 2.0)
        # `ordo map`'s per-frame path honours calibration_size.json too.
        observation = read_observation(index_capture(output), "000001")
        assert_allclose(observation.intrinsics.fx, 7.5)
        assert_allclose(observation.intrinsics.cy, 3.125)
        # A point 1 m ahead of a GL camera (−Z) lands on optical +Z.
        camera_to_world = observations[1].camera_to_world
        ahead_world = np.asarray(camera_to_world.rotation) @ [0, 0, 1.0]
        assert_allclose(ahead_world, self.poses[1][:3, :3] @ [0, 0, -1.0], atol=1e-7)
        with Image.open(output / "confidence" / "000000.png") as confidence:
            self.assertEqual(np.array(confidence)[0, :3].tolist(), [0, 1, 2])
        self.assertTrue((output / "rgb.mp4").is_symlink())

    def test_converts_depthless_export_without_metadata(self) -> None:
        output = self.root / "stray"
        report = convert_multiscan(
            self.source, output=output, intrinsics_size=(640, 480)
        )
        self.assertEqual(report["frames_written"], 3)
        self.assertFalse((output / "depth").exists())
        track = read_camera_track(output)
        self.assertEqual(track.calibration_size, (320, 240))
        self.assertEqual(sorted(track.poses), ["000000", "000001", "000002"])
        assert_allclose(track.shared_calibration.fx, 300.0)
        with self.assertRaisesRegex(ValueError, "already exists"):
            convert_multiscan(self.source, output=output)

    def test_rejects_intrinsics_with_different_aspect(self) -> None:
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            convert_multiscan(
                self.source, output=self.root / "x", intrinsics_size=(640, 360)
            )
