from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from ordo.walk_geometry import (
    declared_up_from_cameras,
    fit_scale_free_floor,
    scale_from_baseline,
    scale_from_length,
    stereo_extrinsics,
)
from ordo.walk_sfm import MatchPlan, StereoPair, plan_pairs


def _rotation_y(deg: float) -> NDArray[np.float64]:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _pose(
    rotation: NDArray[np.float64], centre: NDArray[np.float64]
) -> NDArray[np.float64]:
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = centre
    return pose


class StereoExtrinsicsTests(TestCase):
    def test_recovers_baseline_direction_and_toe_in_across_moving_rig(self) -> None:
        # Right camera 0.06 units to the right (+X of left), toed in by 2°.
        right_in_left = _pose(_rotation_y(-2.0), np.array([0.06, 0.0, 0.0]))
        pairs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for k in range(10):
            left = _pose(_rotation_y(10.0 * k), np.array([k * 0.3, 0.0, k * 0.1]))
            pairs.append((left, left @ right_in_left))
        result = stereo_extrinsics(pairs)
        self.assertAlmostEqual(result.baseline_sfm, 0.06, places=9)
        self.assertAlmostEqual(result.baseline_iqr_sfm, 0.0, places=9)
        assert_allclose(result.right_centre_in_left, (1.0, 0.0, 0.0), atol=1e-9)
        self.assertAlmostEqual(result.relative_rotation_deg, 2.0, places=6)
        self.assertLess(result.rotation_spread_deg_p90, 1e-6)
        # x_right = R x_left + t: the right centre maps to the origin.
        centre = np.array([0.06, 0.0, 0.0, 1.0])
        assert_allclose((result.right_from_left @ centre)[:3], 0.0, atol=1e-9)

    def test_spread_reflects_noisy_per_frame_baselines(self) -> None:
        pairs = [
            (np.eye(4), _pose(np.eye(3), np.array([b, 0.0, 0.0])))
            for b in (0.9, 1.0, 1.0, 1.1)
        ]
        result = stereo_extrinsics(pairs)
        self.assertAlmostEqual(result.baseline_sfm, 1.0)
        self.assertAlmostEqual(result.baseline_relative_mad, 0.05)

    def test_needs_two_frames(self) -> None:
        with self.assertRaises(ValueError):
            stereo_extrinsics([(np.eye(4), np.eye(4))])


class ScaleTests(TestCase):
    def test_baseline_fixes_metres_per_unit(self) -> None:
        scale = scale_from_baseline(baseline_sfm=0.25, baseline_m=0.064)
        self.assertEqual(scale.status, "metric")
        assert scale.metres_per_unit is not None
        self.assertAlmostEqual(scale.metres_per_unit, 0.256)

    def test_length_scale_matches_measure_scale_rule(self) -> None:
        scale = scale_from_length((0.0, 0.0, 0.0), (3.0, 4.0, 0.0), length_m=10.0)
        self.assertEqual(scale.metres_per_unit, 2.0)

    def test_rejects_invented_or_degenerate_inputs(self) -> None:
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                scale_from_baseline(baseline_sfm=1.0, baseline_m=bad)
        with self.assertRaisesRegex(ValueError, "distinct"):
            scale_from_length((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), length_m=1.0)


class FloorTests(TestCase):
    def test_finds_tilted_floor_below_cameras_in_arbitrary_units(self) -> None:
        rng = np.random.default_rng(0)
        tilt = _rotation_y(0.0) @ np.array(
            [[1, 0, 0], [0, np.cos(0.1), -np.sin(0.1)], [0, np.sin(0.1), np.cos(0.1)]]
        )
        # World "up" is -Y (camera image-up convention); floor at y = +7 units.
        floor = np.column_stack(
            (rng.uniform(-50, 50, 5000), np.full(5000, 7.0), rng.uniform(-50, 50, 5000))
        )
        shelves = np.column_stack(
            (rng.uniform(-50, 50, 3000), rng.uniform(-3, 7, 3000), np.full(3000, 20.0))
        )
        points = np.vstack((floor, shelves)) @ tilt.T
        cameras = np.column_stack(
            (np.linspace(-20, 20, 30), np.zeros(30), np.zeros(30))
        )
        cameras = cameras @ tilt.T
        poses = [_pose(tilt, c) for c in cameras]
        up = declared_up_from_cameras(poses)
        fit = fit_scale_free_floor(points, cameras, declared_up=up)
        self.assertEqual(fit.status, "supported")
        self.assertAlmostEqual(fit.camera_height_median, 7.0, delta=0.05)
        self.assertLess(fit.tilt_from_declared_up_deg, 1.0)


class PlanPairsTests(TestCase):
    def test_sequential_window_and_stereo_neighbours(self) -> None:
        left = [f"s/left/f{i:06d}.jpg" for i in range(5)]
        right = [f"s/right/f{i:06d}.jpg" for i in range(5)]
        pairs = plan_pairs(
            {"s/left": left, "s/right": right},
            stereo=[StereoPair(left="s/left", right="s/right")],
            plan=MatchPlan(
                sequential_overlap=1, quadratic_steps=1, stereo_neighbours=1
            ),
        )
        self.assertIn((left[0], left[1]), pairs)
        self.assertIn((left[0], left[2]), pairs)  # quadratic step 2
        self.assertNotIn((left[0], left[3]), pairs)
        self.assertIn((left[2], right[2]), pairs)
        self.assertIn((left[2], right[3]), pairs)
        self.assertNotIn((left[0], right[2]), pairs)
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(a < b for a, b in pairs))
