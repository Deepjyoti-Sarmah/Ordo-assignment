import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase, skipUnless

import numpy as np
from numpy.testing import assert_allclose
from PIL import Image

from ordo.capture import index_capture, read_observation
from ordo.floor import fit_floor
from ordo.fusion import VoxelAccumulator
from ordo.ledger import RgbSample, build_ledger
from ordo.pairing import OFFSETS, judge_pairing, score_offsets

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
IDENTITY_ROW = "0,0,0,0,0,0,1"


class FusionTests(TestCase):
    def test_voxel_centroid_colour_and_view_support(self) -> None:
        fusion = VoxelAccumulator(voxel_size_m=0.1)
        # Two frames see voxel (0,0,0); only the first sees voxel (1,0,0).
        fusion.add_frame(
            np.array([[0.01, 0.02, 0.03], [0.03, 0.02, 0.01], [0.15, 0.0, 0.0]]),
            rgb=np.array([[0, 0, 0], [100, 100, 100], [255, 0, 0]], np.uint8),
        )
        fusion.add_frame(
            np.array([[0.05, 0.05, 0.05]]), rgb=np.array([[200, 200, 200]], np.uint8)
        )
        cloud = fusion.result()
        self.assertEqual(cloud.view_support.tolist(), [2, 1])
        self.assertEqual(cloud.point_support.tolist(), [3, 1])
        assert_allclose(cloud.xyz_m, [[0.03, 0.03, 0.03], [0.15, 0, 0]], atol=1e-12)
        assert cloud.rgb is not None
        self.assertEqual(cloud.rgb.tolist(), [[100, 100, 100], [255, 0, 0]])

    def test_rejects_mixing_coloured_and_uncoloured_frames(self) -> None:
        fusion = VoxelAccumulator(voxel_size_m=0.1)
        fusion.add_frame(np.zeros((1, 3)), rgb=None)
        with self.assertRaisesRegex(ValueError, "every frame or none"):
            fusion.add_frame(np.zeros((1, 3)), rgb=np.zeros((1, 3), np.uint8))


class FloorTests(TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        grid = rng.uniform(0, 4, size=(4000, 2))
        self.floor = np.column_stack((grid[:, 0], np.full(4000, -0.2), grid[:, 1]))
        self.ceiling = self.floor + [0, 2.6, 0]
        self.wall = np.column_stack((np.zeros(3000), *rng.uniform(0, 2.4, (2, 3000))))
        self.cameras = np.array([[1.0, 1.3, 1.0], [2.0, 1.4, 2.0], [3.0, 1.5, 1.0]])

    def test_selects_floor_not_ceiling_and_reports_camera_height(self) -> None:
        points = np.vstack((self.floor, self.ceiling, self.wall))
        fit = fit_floor(points, self.cameras, declared_up=(0.0, 1.0, 0.0))
        self.assertEqual(fit.status, "supported")
        assert fit.floor is not None
        assert_allclose(fit.floor.normal, [0, 1, 0], atol=1e-6)
        self.assertAlmostEqual(fit.floor.offset_m, -0.2, delta=1e-6)
        self.assertAlmostEqual(fit.floor.camera_height_min_m, 1.5, delta=1e-6)

    def test_walls_only_is_unsupported(self) -> None:
        fit = fit_floor(self.wall, self.cameras, declared_up=(0.0, 1.0, 0.0))
        self.assertEqual(fit.status, "unsupported")
        self.assertIsNone(fit.floor)


class PairingTests(TestCase):
    def test_offset_zero_wins_when_rgb_edges_match_depth_edges(self) -> None:
        def scene(edge: int) -> tuple[np.ndarray, np.ndarray]:
            depth = np.full((12, 16), 2.0)
            depth[:, edge:] = 1.0
            rgb = np.zeros((12, 16, 3), np.uint8)
            rgb[:, edge:] = 255
            return depth, rgb

        depth, _ = scene(8)
        neighbours = [scene(8 + o * 2)[1] for o in OFFSETS]
        scores = score_offsets(depth, neighbours)
        assert scores is not None
        self.assertEqual(OFFSETS[int(np.argmax(scores))], 0)

    def test_judgement_needs_enough_frames_and_a_clear_winner(self) -> None:
        good = (0.1, 0.1, 0.2, 0.5, 0.2, 0.1, 0.1)
        bad = (0.1, 0.1, 0.6, 0.3, 0.2, 0.1, 0.1)
        self.assertEqual(judge_pairing([good] * 9).status, "assumed")
        self.assertEqual(judge_pairing([good] * 10).status, "verified_by_image_check")
        self.assertEqual(
            judge_pairing([bad] * 10).status, "contradicted_by_image_check"
        )
        self.assertEqual(judge_pairing([good] * 6 + [bad] * 4).status, "assumed")


def _write_capture(
    root: Path,
    *,
    frames: int,
    odometry_rows: list[str] | None = None,
    header: str = "timestamp, frame, x, y, z, qx, qy, qz, qw",
) -> list[int]:
    """Identity-pose camera facing a two-depth step whose edge column moves."""
    (root / "depth").mkdir(parents=True)
    (root / "confidence").mkdir()
    (root / "camera_matrix.csv").write_text("40,0,32\n0,40,24\n0,0,1\n")
    edges = [6 + (k * 7) % 20 for k in range(frames)]
    for k, edge in enumerate(edges):
        depth = np.full((24, 32), 2000, np.uint16)
        depth[:, edge:] = 1500
        Image.fromarray(depth).save(root / "depth" / f"{k:06d}.png")
        confidence = np.full((24, 32), 2, np.uint8)
        confidence[0, :] = 1  # low-confidence row must be dropped
        Image.fromarray(confidence).save(root / "confidence" / f"{k:06d}.png")
    rows = odometry_rows or [
        f"{100 + k / 15:.6f},{k:06d},{IDENTITY_ROW}" for k in range(frames)
    ]
    (root / "odometry.csv").write_text(header + "\n" + "\n".join(rows) + "\n")
    return edges


def _write_video(path: Path, edges: list[int]) -> None:
    # 64×48 video = 2× the depth raster; white where depth is 1.5 m.
    frames = np.zeros((len(edges), 48, 64, 3), np.uint8)
    for k, edge in enumerate(edges):
        frames[k, :, 2 * edge :] = 255
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "64x48", "-r", "15", "-i", "-", "-c:v", "mpeg4", "-q:v", "1",
            "-pix_fmt", "yuv420p", str(path),
        ],
        input=frames.tobytes(),
        check=True,
    )  # fmt: skip


def _run_map(capture: Path, output: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, "-m", "ordo", "map", "--capture", str(capture),
            "--output", str(output), "--frame-stride", "1", "--voxel-size-m", "0.05",
            "--min-view-support", "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip


def _obj(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AssertionError(f"expected JSON object, got {value!r}")
    return cast(dict[str, object], value)


class LedgerTests(TestCase):
    def test_missing_pose_is_null_with_reason_and_gap_span(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            rows = [
                "10.0,000000,1,2,3,0,0,0.7071067811865476,0.7071067811865476",
                "10.1,000001," + IDENTITY_ROW,
                "10.9,000004," + IDENTITY_ROW,
            ]
            _write_capture(root, frames=5, odometry_rows=rows)
            index = index_capture(root)
            ledger = build_ledger(
                index,
                image_size=(64, 48),
                depth_size=(32, 24),
                rgb_samples={"000000": RgbSample(ordinal=0, pts_s=0.0)},
                rgb_missing_reason="no encoded sample with this ordinal",
                fusion_status={},
            )
        summary = _obj(ledger["summary"])
        self.assertEqual(summary["frames"], 5)
        self.assertEqual(summary["posed"], 3)
        self.assertEqual(summary["longest_missing_pose_run_frames"], 2)
        span = summary["longest_missing_pose_span_s"]
        assert isinstance(span, float)
        self.assertAlmostEqual(span, 0.8, delta=1e-9)
        records = cast(list[object], ledger["frames"])
        missing = _obj(records[2])
        self.assertIsNone(missing["pose"])
        self.assertIsNone(missing["timestamp_s"])
        self.assertEqual(
            missing["pose_missing_reason"], "no odometry row for this frame ID"
        )
        # +90° about Z: camera X maps to world Y; translation kept in metres.
        first = _obj(_obj(records[0])["pose"])["camera_to_world"]
        assert_allclose(
            cast(list[list[float]], first),
            [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]],
            atol=1e-12,
        )
        self.assertEqual(
            _obj(records[0])["intrinsics_depth_px"],
            {"fx": 20.0, "fy": 20.0, "cx": 16.0, "cy": 12.0},
        )

    def test_per_frame_intrinsics_override_shared_matrix(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            _write_capture(
                root,
                frames=1,
                header="timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy",
                odometry_rows=[f"1,000000,{IDENTITY_ROW},80,60,30,20"],
            )
            index = index_capture(root)
            observation = read_observation(index, "000000", image_size=(64, 48))
        self.assertEqual(index.track.export_format, "per_frame_intrinsics")
        k = observation.intrinsics
        self.assertEqual((k.fx, k.fy, k.cx, k.cy), (40.0, 30.0, 15.0, 10.0))


class MapCommandTests(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.capture = Path(directory.name) / "capture"
        self.output = Path(directory.name) / "output"

    @skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
    def test_coloured_map_with_verified_pairing_and_unpaired_tail(self) -> None:
        edges = _write_capture(self.capture, frames=70)
        _write_video(self.capture / "rgb.mp4", edges[:66])  # last 4 frames lack RGB
        result = _run_map(self.capture, self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = _obj(json.loads((self.output / "report.json").read_text()))
        pairing = _obj(report["pairing"])
        self.assertEqual(pairing["status"], "verified_by_image_check", pairing)
        video = _obj(pairing["video"])
        self.assertEqual(
            video["frames_without_rgb"], ["000066", "000067", "000068", "000069"]
        )
        frames = _obj(report["frames"])
        self.assertEqual(frames["fused"], 66)
        ledger = _obj(json.loads((self.output / "ledger.json").read_text()))
        last = _obj(cast(list[object], ledger["frames"])[-1])
        self.assertIsNone(last["rgb"])
        self.assertEqual(last["fusion"], "excluded: no paired RGB sample")
        self.assertEqual(_obj(ledger["summary"])["pose_coverage"], 1.0)
        samples = _obj(report["depth_samples"])
        self.assertEqual(samples["low_confidence"], 66 * 32)
        vertices = _read_ply(self.output / "cloud.ply")
        names = vertices.dtype.names
        assert names is not None
        self.assertIn("red", names)
        near = vertices[np.abs(vertices["z"] - 1.5) < 0.03]
        far = vertices[np.abs(vertices["z"] - 2.0) < 0.03]
        self.assertGreater(len(near), 0)
        self.assertGreater(len(far), 0)
        self.assertEqual(len(near) + len(far), len(vertices))  # no interpolated depths
        self.assertGreater(float(np.median(near["red"])), 200)
        self.assertLess(float(np.median(far["red"])), 55)
        for name in ("topdown.png", "trajectory.csv", "scene.json"):
            self.assertTrue((self.output / name).is_file(), name)
        scene = _obj(json.loads((self.output / "scene.json").read_text()))
        self.assertEqual(len(cast(list[object], scene["path_m"])), 70)
        gap = _obj(report["trajectory"])["start_end_gap_m"]
        self.assertEqual(gap, 0.0)

    def test_without_video_cloud_is_uncoloured_and_pairing_unavailable(self) -> None:
        _write_capture(self.capture, frames=3)
        result = _run_map(self.capture, self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = _obj(json.loads((self.output / "report.json").read_text()))
        self.assertEqual(_obj(report["pairing"])["status"], "unavailable")
        names = _read_ply(self.output / "cloud.ply").dtype.names
        assert names is not None
        self.assertNotIn("red", names)
        self.assertEqual(_obj(report["floor"])["status"], "unsupported")
        self.assertIn("NOT floor-aligned", str(_obj(report["plan"])["label"]))

    def test_malformed_odometry_is_an_input_error(self) -> None:
        _write_capture(
            self.capture, frames=2, odometry_rows=["1,000000,nan,0,0,0,0,0,1"]
        )
        result = _run_map(self.capture, self.output)
        self.assertEqual(result.returncode, 1)
        self.assertIn("000000", result.stderr)
        self.assertFalse((self.output / "report.json").exists())


def _read_ply(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    types = {"float": "<f4", "uchar": "u1", "ushort": "<u2"}
    fields = [
        (line.split()[2], types[line.split()[1]])
        for line in raw[:end].decode().splitlines()
        if line.startswith("property ")
    ]
    return np.frombuffer(raw[end:], dtype=fields)
