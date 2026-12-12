"""Synthetic checks of the hardware-evidence metric functions."""

import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.benchmark import hardware_evidence as hw


class IntervalTests(unittest.TestCase):
    def test_constant_30fps_has_no_drops_and_is_cfr(self) -> None:
        stats = hw.interval_stats(np.arange(301) / 30.0)
        self.assertAlmostEqual(stats.nominal_fps, 30.0, places=6)
        self.assertEqual(stats.implied_dropped_frames, 0)
        self.assertFalse(stats.is_vfr)

    def test_missing_frames_are_counted_as_drops(self) -> None:
        pts = np.delete(np.arange(100) / 30.0, [10, 50, 51])
        stats = hw.interval_stats(pts)
        self.assertEqual(stats.gaps_over_1_5x, 2)
        self.assertEqual(stats.implied_dropped_frames, 3)
        self.assertTrue(stats.is_vfr)


class SharpnessTests(unittest.TestCase):
    def test_blurring_lowers_laplacian_variance(self) -> None:
        rng = np.random.default_rng(0)
        sharp = rng.integers(0, 256, size=(64, 64)).astype(np.uint8)
        kernel = np.ones(5) / 5
        blurred = np.apply_along_axis(
            lambda r: np.convolve(r, kernel, "same"), 1, sharp
        )
        self.assertLess(
            hw.laplacian_variance(blurred.astype(np.uint8)),
            hw.laplacian_variance(sharp) / 2,
        )
        self.assertEqual(hw.laplacian_variance(np.full((8, 8), 7, np.uint8)), 0.0)


class MotionTests(unittest.TestCase):
    def test_constant_velocity_and_yaw_rate_in_body_frame(self) -> None:
        t = np.arange(5) / 3.0
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[:, 0, 3] = 0.6 * t  # 0.6 units/s along world X
        # Yaw about the camera's own +Y (down) axis at 30 deg/s.
        poses[:, :3, :3] = Rotation.from_rotvec(
            np.outer(np.radians(30) * t, [0, 1, 0])
        ).as_matrix()
        motion = hw.camera_motion(poses, t)
        np.testing.assert_allclose(motion.speed, 0.6, rtol=1e-12)
        np.testing.assert_allclose(motion.angular_deg_s, 30.0, rtol=1e-9)
        np.testing.assert_allclose(
            motion.body_rate_rad_s[:, 1], math.radians(30), rtol=1e-9
        )
        np.testing.assert_allclose(motion.body_rate_rad_s[:, [0, 2]], 0.0, atol=1e-12)

    def test_one_frame_offset_error_is_speed_times_interval(self) -> None:
        error = hw.offset_position_error(np.array([0.9, -1.2]), offset_s=1 / 30)
        np.testing.assert_allclose(error, [0.03, 0.04])


class GeometryTests(unittest.TestCase):
    def test_pinhole_crop_boundaries(self) -> None:
        points = np.array(
            [
                [0.0, 0.0, 1.0],  # centre
                [0.99, 0.0, 1.0],  # 44.7 deg: inside a 90 deg HFOV
                [1.01, 0.0, 1.0],  # 45.3 deg: outside
                [0.0, 0.6, 1.0],  # outside vertically for aspect 0.5625
                [0.0, 0.0, -1.0],  # behind
            ]
        )
        outside = hw.outside_pinhole_crop(points, hfov_deg=90.0, aspect=0.5625)
        self.assertEqual(outside.tolist(), [False, False, True, True, True])

    def test_equidistant_fisheye_angle_is_radius(self) -> None:
        self.assertAlmostEqual(hw.fisheye_angle_rad(1.2, [0, 0, 0, 0]), 1.2, places=9)
        # A model that folds back before reaching the radius has no answer.
        self.assertTrue(math.isnan(hw.fisheye_angle_rad(2.0, [-0.5, 0, 0, 0])))

    def test_row_skew_recovers_readout_slope(self) -> None:
        rows = np.linspace(0, 480, 200)
        dx = 0.3 + 2.5 * rows / 480
        self.assertAlmostEqual(
            hw.row_skew_slope(rows, dx, height_px=480), 2.5, places=9
        )


if __name__ == "__main__":
    unittest.main()
