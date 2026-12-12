import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
from numpy.testing import assert_allclose
from PIL import Image

from ordo.bonn import (
    T_M,
    T_ROS,
    MarkerPose,
    Stamped,
    associate_depth_to_rgb,
    camera_to_world,
    convert_bonn,
    depth_counts_to_mm,
    factor_sensor_to_marker,
    interpolate_marker_pose,
    quaternion_to_matrix,
)
from ordo.capture import index_capture, read_observation
from ordo.video import probe_video

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _yaw(degrees: float) -> np.ndarray:
    half = math.radians(degrees) / 2
    return quaternion_to_matrix((0.0, 0.0, math.sin(half), math.cos(half)))


class PoseChainTests(TestCase):
    def test_rigid_pose_with_depth_scale_reproduces_publisher_affine_chain(
        self,
    ) -> None:
        sensor = factor_sensor_to_marker()
        self.assertAlmostEqual(sensor.scale, 1.0593, places=3)
        self.assertLess(sensor.anisotropy, 1e-3)
        marker = np.eye(4)
        marker[:3, :3] = _yaw(30)
        marker[:3, 3] = (0.5, -1.0, 2.0)
        camera_point = np.array([0.4, -0.2, 2.5])  # metres, optical frame
        publisher = (np.linalg.inv(T_ROS) @ marker @ T_ROS @ T_M) @ [*camera_point, 1]
        pose = camera_to_world(marker, sensor)
        ours = pose @ [*(sensor.scale * camera_point), 1]
        # Folding an isotropic scale into depth is exact up to T_m's anisotropy.
        assert_allclose(ours[:3], publisher[:3], atol=1e-3)
        assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-12)

    def test_interpolates_between_bracketing_samples_and_never_extrapolates(
        self,
    ) -> None:
        first, second = np.eye(4), np.eye(4)
        second[:3, :3] = _yaw(90)
        second[:3, 3] = (1.0, 0.0, 0.0)
        poses = [
            MarkerPose(timestamp_s=10.0, matrix=first),
            MarkerPose(timestamp_s=10.1, matrix=second),
            MarkerPose(timestamp_s=11.0, matrix=second),
        ]
        middle = interpolate_marker_pose(poses, 10.05, max_bracket_s=0.2)
        assert middle is not None
        assert_allclose(middle[:3, 3], (0.5, 0, 0), atol=1e-9)
        assert_allclose(middle[:3, :3], _yaw(45), atol=1e-9)
        self.assertIsNone(interpolate_marker_pose(poses, 9.9, max_bracket_s=0.2))
        self.assertIsNone(interpolate_marker_pose(poses, 11.1, max_bracket_s=0.2))
        self.assertIsNone(interpolate_marker_pose(poses, 10.5, max_bracket_s=0.2))


class ConversionPrimitiveTests(TestCase):
    def test_association_is_one_to_one_and_keeps_leftovers(self) -> None:
        depth = [Stamped(timestamp_s=t, path=f"d{t}") for t in (1.0, 1.01, 2.0)]
        rgb = [Stamped(timestamp_s=t, path=f"r{t}") for t in (1.005, 3.0)]
        pairs, lone_depth, lone_rgb = associate_depth_to_rgb(depth, rgb, max_gap_s=0.02)
        self.assertEqual(
            [(p.depth.path, p.rgb.path) for p in pairs], [("d1.0", "r1.005")]
        )
        self.assertAlmostEqual(pairs[0].gap_s, 0.005)
        self.assertEqual([d.path for d in lone_depth], ["d1.01", "d2.0"])
        self.assertEqual([r.path for r in lone_rgb], ["r3.0"])

    def test_depth_counts_convert_at_5000_per_metre(self) -> None:
        counts = np.array([[0, 5000, 12345]], dtype=np.uint16)
        self.assertEqual(
            depth_counts_to_mm(counts, scale=1.0).tolist(), [[0, 1000, 2469]]
        )
        self.assertEqual(depth_counts_to_mm(counts, scale=1.0593)[0, 1], 1059)


@skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
class ConvertBonnTests(TestCase):
    def test_writes_stray_layout_and_ledgers_missing_pose(self) -> None:
        with TemporaryDirectory() as tmp:
            sequence, output = Path(tmp) / "seq", Path(tmp) / "out"
            (sequence / "rgb").mkdir(parents=True)
            (sequence / "depth").mkdir()
            rgb_rows, depth_rows = ["# rgb"], ["# depth"]
            for i, t in enumerate((100.00, 100.033, 100.5)):
                colour = np.full((480, 640, 3), 40 * i, np.uint8)
                Image.fromarray(colour).save(sequence / "rgb" / f"{i}.png")
                depth = np.full((480, 640), 10000, np.uint16)  # 2 m
                Image.fromarray(depth).save(sequence / "depth" / f"{i}.png")
                rgb_rows.append(f"{t + 0.004:.6f} rgb/{i}.png")
                depth_rows.append(f"{t:.6f} depth/{i}.png")
            (sequence / "rgb.txt").write_text("\n".join(rgb_rows) + "\n")
            (sequence / "depth.txt").write_text("\n".join(depth_rows) + "\n")
            # Ground truth covers only the first two frames.
            (sequence / "groundtruth.txt").write_text(
                "99.99 0 0 0 0 0 0 1\n100.04 0.1 0 0 0 0 0 1\n"
            )
            provenance = convert_bonn(sequence, output=output, scale_policy="rigid")

            frames = provenance["frames"]
            assert isinstance(frames, dict)
            self.assertEqual(frames["missing_pose"], ["000002"])
            association = provenance["association"]
            assert isinstance(association, dict)
            self.assertAlmostEqual(float(association["gap_s_max"]), 0.004, places=6)
            index = index_capture(output)
            self.assertEqual(sorted(index.track.poses), ["000000", "000001"])
            self.assertEqual(sorted(index.depth_paths), ["000000", "000001", "000002"])
            self.assertEqual(index.track.declared_calibration_size, (640, 480))
            observation = read_observation(index, "000000")
            self.assertTrue(np.all(observation.depth_m == 2.0))
            self.assertAlmostEqual(observation.intrinsics.fx, 542.822841)
            self.assertEqual(len(probe_video(output / "rgb.mp4").sample_pts_s), 3)
            written = json.loads((output / "provenance.json").read_text())
            self.assertFalse(written["distortion"]["applied"])
