import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from PIL import Image

from ordo.capture import CameraIntrinsics, CameraToWorld, DepthObservation
from ordo.projection import project_depth_to_world


class ProjectionTests(TestCase):
    def test_projects_off_centre_axial_depth_and_omits_zero(self) -> None:
        depth_m = np.array([[2.0, 0.0], [1.0, 4.0]])
        depth_m.setflags(write=False)
        observation = DepthObservation(
            frame_id="000004",
            depth_m=depth_m,
            intrinsics=CameraIntrinsics(fx=2.0, fy=4.0, cx=0.5, cy=0.5),
            camera_to_world=CameraToWorld(
                rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                translation_m=(2.0, 3.0, 4.0),
            ),
        )
        # +90° about optical camera Z maps (x, y, z) to (-y, x, z).
        assert_allclose(
            project_depth_to_world(observation),
            [[2.25, 2.5, 6.0], [1.875, 2.75, 5.0], [1.5, 4.0, 8.0]],
            rtol=0,
            atol=1e-12,
        )


class ReconstructCommandTests(TestCase):
    def setUp(self) -> None:
        with_cleanup = TemporaryDirectory()
        self.addCleanup(with_cleanup.cleanup)
        self.capture = Path(with_cleanup.name) / "capture"
        self.output = Path(with_cleanup.name) / "output"
        (self.capture / "depth").mkdir(parents=True)
        (self.capture / "camera_matrix.csv").write_text("960,0,480\n0,720,480\n0,0,1\n")
        self.odometry = self.capture / "odometry.csv"
        self.odometry.write_text(
            "timestamp, frame, x, y, z, qx, qy, qz, qw\n"
            "1,000009,10,0,0,0,0.7071067811865476,0,0.7071067811865476\n"
            "2,000003,1,0,0,0,0,0,1\n"
        )
        for frame_id, row, col, mm in [("000003", 0, 0, 2000), ("000009", 1, 2, 750)]:
            depth = np.zeros((3, 4), dtype=np.uint16)
            depth[row, col] = mm
            Image.fromarray(depth).save(self.capture / "depth" / f"{frame_id}.png")

    def run_reconstruct(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "ordo",
                "reconstruct",
                "--capture",
                str(self.capture),
                "--output",
                str(self.output),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_writes_metres_and_reports_zero_depth_and_unavailable_evidence(
        self,
    ) -> None:
        result = self.run_reconstruct()
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.output / "cloud.ply").open("rb") as cloud:
            self.assertEqual(cloud.readline().strip(), b"ply")
            self.assertEqual(
                cloud.readline().strip(), b"format binary_little_endian 1.0"
            )
            header: list[bytes] = []
            while (line := cloud.readline().strip()) and line != b"end_header":
                header.append(line)
            self.assertIn(b"element vertex 2", header)
            self.assertEqual(
                [line for line in header if line.startswith(b"property ")],
                [b"property double x", b"property double y", b"property double z"],
            )
            xyz = np.frombuffer(cloud.read(), dtype="<f8").reshape(-1, 3)
        # Resized K is (fx=2, fy=1.5, cx=1, cy=1). ID 3 and ID 9
        # have different depth and translation and occur in reversed CSV order.
        assert_allclose(xyz, [[0, -4 / 3, 2], [10.75, 0, -0.375]], rtol=0, atol=1e-12)
        report: object = json.loads((self.output / "report.json").read_text())
        self.assertIsInstance(report, dict)
        self.assertEqual(
            report,
            {
                "status": "inconclusive",
                "frames": [
                    {"frame_id": "000003", "valid_points": 1, "omitted_zero_depth": 11},
                    {"frame_id": "000009", "valid_points": 1, "omitted_zero_depth": 11},
                ],
                "geometry": {
                    "status": "inconclusive",
                    "reason": "No geometry recipe for this capture.",
                },
            },
        )

    def test_wall_fit_excludes_both_held_out_views(self) -> None:
        # Exercise the pinned recipe's fixed raster windows with generated planes,
        # not with sample media or assumed sample correspondences.
        self.capture = self.capture.rename(self.capture.with_name("8653a2142b"))
        self.odometry = self.capture / "odometry.csv"
        for path in (self.capture / "depth").iterdir():
            path.unlink()
        (self.capture / "camera_matrix.csv").write_text(
            "1500,0,960\n0,1500,720\n0,0,1\n"
        )
        self.odometry.write_text(
            "timestamp,frame,x,y,z,qx,qy,qz,qw\n"
            "1,000220,0,0,0,0,0,0,1\n"
            "2,000225,0.15,-0.36,0,0,0,0,1\n"
            "3,000230,0.20,-0.55,0,0,0,0,1\n"
        )
        for frame_id, mm in [("000220", 2000), ("000225", 2040), ("000230", 2070)]:
            Image.fromarray(np.full((192, 256), mm, dtype=np.uint16)).save(
                self.capture / "depth" / f"{frame_id}.png",
            )
        result = self.run_reconstruct()
        self.assertEqual(result.returncode, 0, result.stderr)
        report: object = json.loads((self.output / "report.json").read_text())
        # These are report contracts: 4 cm passes, 7 cm fails. Fitting all
        # views together could incorrectly make both cases pass.
        self.assertEqual(_field(report, "status"), "fail")
        geometry = _field(report, "geometry")
        wall = _field(geometry, "wall")
        self.assertEqual(_field(_field(wall, "reference"), "frame_id"), "000220")
        held_out = _field(wall, "held_out")
        if not isinstance(held_out, list):
            self.fail("expected a JSON list of held-out views")
        # The container is validated; keep its elements opaque until checked.
        views = cast(list[object], held_out)
        self.assertEqual([_field(v, "frame_id") for v in views], ["000225", "000230"])
        self.assertEqual([_field(v, "status") for v in views], ["pass", "fail"])
        for view, expected in zip(views, (4.0, 7.0), strict=True):
            p90 = _field(view, "p90_cm")
            if not isinstance(p90, float):
                self.fail("expected a floating-point wall residual")
            self.assertAlmostEqual(p90, expected, delta=1e-10)
        self.assertEqual(_field(_field(geometry, "feature"), "status"), "inconclusive")

    def test_rejects_depth_with_a_different_raster_shape(self) -> None:
        path = self.capture / "depth" / "000009.png"
        Image.fromarray(np.zeros((4, 3), dtype=np.uint16)).save(path)
        self.assert_input_error(path, "000009", "inconsistent depth raster")

    def test_reports_missing_pose_by_source_id(self) -> None:
        self.odometry.write_text(self.odometry.read_text().split("2,000003")[0])
        self.assert_input_error(self.odometry, "000003", "missing pose")

    def test_reports_missing_depth_by_source_id(self) -> None:
        path = self.capture / "depth" / "000009.png"
        path.unlink()
        self.assert_input_error(path, "000009", "missing depth")

    def test_reports_duplicate_pose_by_source_id(self) -> None:
        self.odometry.write_text(self.odometry.read_text() + "3,000003,9,0,0,0,0,0,1\n")
        self.assert_input_error(self.odometry, "000003", "duplicate pose")

    def test_reports_non_finite_pose_by_source_id(self) -> None:
        self.odometry.write_text(
            self.odometry.read_text().replace("2,000003,1,", "2,000003,nan,")
        )
        self.assert_input_error(self.odometry, "000003", "finite")

    def test_rejects_eight_bit_depth(self) -> None:
        path = self.capture / "depth" / "000003.png"
        Image.fromarray(np.zeros((3, 4), dtype=np.uint8)).save(path)
        self.assert_input_error(path, "000003", "16-bit grayscale PNG")

    def test_rejects_invalid_shared_intrinsics(self) -> None:
        path = self.capture / "camera_matrix.csv"
        path.write_text("0,0,1\n0,100,1\n0,0,1\n")
        self.assert_input_error(path, "shared calibration", "positive focal lengths")

    def assert_input_error(self, path: Path, *details: str) -> None:
        result = self.run_reconstruct()
        self.assertNotEqual(result.returncode, 0)
        for detail in (str(path), *details):
            self.assertIn(detail, result.stderr)
        self.assertFalse((self.output / "report.json").exists())


def _field(value: object, key: str) -> object:
    if not isinstance(value, dict):
        raise AssertionError(f"expected a JSON object with field {key!r}")
    # Only the container was checked, so field values remain object.
    return cast(dict[object, object], value)[key]
