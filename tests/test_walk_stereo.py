from unittest import TestCase

import cv2
import numpy as np
from numpy.typing import NDArray

from ordo.walk_stereo import (
    FisheyeIntrinsics,
    check_rectified_rows,
    rectify_fisheye_rig,
    rectify_pair,
    stereo_depth_points,
)

WIDTH, HEIGHT, PLANE_Z, BASELINE = 320, 240, 4.0, 0.5


def _render(
    intrinsics: FisheyeIntrinsics, camera_from_world: NDArray[np.float64]
) -> NDArray[np.uint8]:
    """Render a textured fronto-parallel plane z = PLANE_Z through a fisheye."""
    cols, rows = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT))
    pixels = np.stack((cols, rows), axis=-1).reshape(-1, 1, 2)
    normalised = cv2.fisheye.undistortPoints(pixels, intrinsics.k, intrinsics.d)
    rays = np.column_stack((normalised.reshape(-1, 2), np.ones(WIDTH * HEIGHT)))
    world_from_camera = np.linalg.inv(camera_from_world)
    rays_world = rays @ world_from_camera[:3, :3].T
    origin = world_from_camera[:3, 3]
    t = (PLANE_Z - origin[2]) / rays_world[:, 2]
    hit = origin + rays_world * t[:, None]
    rng = np.random.default_rng(5)
    texture = rng.integers(0, 256, size=(400, 400), dtype=np.uint8)
    u = np.clip(((hit[:, 0] + 40) * 5).astype(int), 0, 399)
    v = np.clip(((hit[:, 1] + 40) * 5).astype(int), 0, 399)
    grey = texture[v, u].reshape(HEIGHT, WIDTH)
    return np.repeat(grey[:, :, None], 3, axis=2)


class FisheyeStereoTests(TestCase):
    def test_recovers_plane_depth_in_baseline_units(self) -> None:
        params = np.array([110.0, 110.0, 160.0, 120.0, 0.02, -0.01, 0.0, 0.0])
        intrinsics = FisheyeIntrinsics.from_colmap(params, (WIDTH, HEIGHT))
        right_from_left = np.eye(4)
        right_from_left[0, 3] = -BASELINE  # right camera sits +X of the left
        left = _render(intrinsics, np.eye(4))
        right = _render(intrinsics, right_from_left)
        rig = rectify_fisheye_rig(
            intrinsics,
            intrinsics,
            right_from_left=right_from_left,
            output_size=(WIDTH, HEIGHT),
        )
        self.assertAlmostEqual(rig.baseline, BASELINE)
        left_rect, right_rect = rectify_pair(left, right, rig)
        rows = check_rectified_rows(left_rect, right_rect)
        self.assertLess(rows.median_abs_dy_px, 1.0)
        points = stereo_depth_points(
            left_rect, right_rect, rig, min_disparity_px=2.0, num_disparities=48
        )
        self.assertGreater(len(points.xyz), 1000)
        depth = np.median(points.xyz[:, 2])
        self.assertAlmostEqual(depth, PLANE_Z, delta=0.05 * PLANE_Z)

    def test_excluded_pixels_produce_no_points(self) -> None:
        params = np.array([110.0, 110.0, 160.0, 120.0, 0.0, 0.0, 0.0, 0.0])
        intrinsics = FisheyeIntrinsics.from_colmap(params, (WIDTH, HEIGHT))
        right_from_left = np.eye(4)
        right_from_left[0, 3] = -BASELINE
        rig = rectify_fisheye_rig(
            intrinsics,
            intrinsics,
            right_from_left=right_from_left,
            output_size=(WIDTH, HEIGHT),
        )
        left_rect, right_rect = rectify_pair(
            _render(intrinsics, np.eye(4)), _render(intrinsics, right_from_left), rig
        )
        points = stereo_depth_points(
            left_rect,
            right_rect,
            rig,
            num_disparities=48,
            exclude=np.ones((HEIGHT, WIDTH), np.bool_),
        )
        self.assertEqual(len(points.xyz), 0)

    def test_toed_rig_keeps_a_usable_rectified_focal_and_depth(self) -> None:
        # A rig with ~7 degrees of relative rotation (as measured on the RS
        # rig) made OpenCV's own rectified focal collapse to ~1e-3 px.
        params = np.array([110.0, 110.0, 160.0, 120.0, 0.0, 0.0, 0.0, 0.0])
        intrinsics = FisheyeIntrinsics.from_colmap(params, (WIDTH, HEIGHT))
        angle = np.radians(7.0)
        right_from_left = np.eye(4)
        right_from_left[:3, :3] = [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
        right_from_left[:3, 3] = right_from_left[:3, :3] @ [-BASELINE, 0.0, 0.0]
        rig = rectify_fisheye_rig(
            intrinsics,
            intrinsics,
            right_from_left=right_from_left,
            output_size=(WIDTH, HEIGHT),
        )
        self.assertAlmostEqual(rig.focal_px, 110.0)
        left_rect, right_rect = rectify_pair(
            _render(intrinsics, np.eye(4)), _render(intrinsics, right_from_left), rig
        )
        points = stereo_depth_points(
            left_rect, right_rect, rig, min_disparity_px=2.0, num_disparities=48
        )
        self.assertGreater(len(points.xyz), 1000)
        # Back-projected points lie on the plane z = PLANE_Z in the left frame.
        self.assertAlmostEqual(
            float(np.median(points.xyz[:, 2])), PLANE_Z, delta=0.05 * PLANE_Z
        )
