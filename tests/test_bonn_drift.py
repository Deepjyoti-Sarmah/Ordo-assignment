"""Generated examples for the Bonn odometry and metric interfaces."""

import unittest

import numpy as np

from scripts.benchmark import bonn_drift as drift


class DriftTests(unittest.TestCase):
    def test_alignment_does_not_fit_away_drift_after_two_seconds(self) -> None:
        estimated = np.repeat(np.eye(4)[None, :, :], 4, axis=0)
        estimated[:, :3, 3] = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0)]
        reference = estimated.copy()
        reference[:, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        reference[:, :3, 3] = [(3, 4, 5), (3, 5, 5), (2, 5, 5), (2, 5.5, 5)]

        aligned = drift.align_first_two_seconds(
            estimated,
            reference=reference,
            timestamps_s=np.array([10.1, 11.0, 12.0, 12.05]),
            start_s=10.0,
        )

        np.testing.assert_allclose(aligned[:3], reference[:3], atol=1e-12)
        np.testing.assert_allclose(aligned[-1, :3, 3], [2, 6, 5], atol=1e-12)

    def test_drift_metrics_measure_known_endpoint_error_and_return(self) -> None:
        reference = np.repeat(np.eye(4)[None, :, :], 3, axis=0)
        reference[:, 0, 3] = [0, 1, 0.125]
        aligned = reference.copy()
        aligned[-1, 0, 3] = 0.5

        result = drift.measure_drift(aligned, reference=reference)

        self.assertAlmostEqual(result.ate_rmse_m, 0.21650635094610965)
        self.assertAlmostEqual(result.endpoint_drift_cm, 37.5)
        self.assertAlmostEqual(result.endpoint_drift_pct, 20.0)
        self.assertAlmostEqual(result.rpe_m_per_m, 0.2)
        self.assertAlmostEqual(result.reference_gap_m, 0.125)
        self.assertAlmostEqual(result.estimated_gap_m, 0.5)

    def test_relative_error_compares_motion_in_each_camera_frame(self) -> None:
        reference = np.repeat(np.eye(4)[None, :, :], 2, axis=0)
        reference[1, 0, 3] = 1.0
        aligned = reference.copy()
        aligned[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]

        result = drift.measure_drift(aligned, reference=reference)

        self.assertAlmostEqual(result.ate_rmse_m, 0.0)
        self.assertAlmostEqual(result.rpe_m_per_m, 2**0.5)
        self.assertAlmostEqual(result.rpe_deg_per_m, 90.0)

    def test_pnp_recovers_rigid_source_to_target_motion_despite_outliers(self) -> None:
        xyz = np.random.default_rng(42).uniform([-1, -1, 3], [1, 1, 6], (80, 3))
        camera = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
        angle = 0.15
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        translation_m = np.array([0.15, -0.08, 0.2])
        target = xyz @ rotation.T + translation_m
        uv = target[:, :2] / target[:, 2:] * 500 + [320, 240]
        uv[:20] += [75, -90]

        step = drift.estimate_step(xyz, target_uv_px=uv, camera_matrix=camera)

        if step is None:
            self.fail("PnP rejected 60 exact correspondences out of 80")
        np.testing.assert_allclose(step[:3, :3], rotation, atol=1e-5)
        np.testing.assert_allclose(step[:3, 3], translation_m, atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.det(step[:3, :3])), 1.0)
        self.assertIsNone(
            drift.estimate_step(xyz[:4], target_uv_px=uv[:4], camera_matrix=camera)
        )

    def test_pnp_keeps_short_motion_along_a_wall_with_depth_and_pixel_noise(
        self,
    ) -> None:
        rng = np.random.default_rng(0)
        xyz = rng.uniform([-0.2, -0.4, 1.8], [0.2, 0.4, 1.8], (48, 3))
        xyz[:, 2] += rng.normal(0, 0.005, len(xyz))
        camera = np.array([[542.0, 0, 315], [0, 542, 237], [0, 0, 1]])
        uv = (xyz[:, :2] + [0.015, 0]) / xyz[:, 2:] * 542 + [315, 237]
        uv += rng.normal(0, 0.25, uv.shape)
        uv[:8] += [30, -20]
        xyz[:, 2] += rng.normal(0, 0.006, len(xyz))

        step = drift.estimate_step(xyz, target_uv_px=uv, camera_matrix=camera)

        if step is None:
            self.fail("PnP rejected a valid short-baseline near-planar step")
        # Rotation and translation trade off on a narrow patch of wall; allow
        # 2 cm per axis, but not a spurious decimetre step off the wall.
        np.testing.assert_allclose(step[:3, 3], [0.015, 0, 0], atol=0.02)
