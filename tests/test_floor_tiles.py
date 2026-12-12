"""Synthetic checks for the floor-tile pitch measurement.

A tiled floor with known pitch (SfM units) is generated, observed (a) as a
coloured point cloud on z = 0 and (b) through a synthetic OpenCV-fisheye
camera with a known pose; both paths must recover the pitch.
"""

import math
import unittest

import cv2
import numpy as np
from numpy.typing import NDArray

from scripts.benchmark import floor_tiles as ft

FloatArray = NDArray[np.float64]


def tile_intensity(
    x: FloatArray, y: FloatArray, *, pitch_u: float, pitch_v: float, angle_deg: float
) -> FloatArray:
    """Light tiles (200) with dark grout (120), 1/25 of the pitch wide, rotated by angle_deg."""
    a = math.radians(angle_deg)
    u = x * math.cos(a) + y * math.sin(a) + 0.05
    v = -x * math.sin(a) + y * math.cos(a) + 0.02
    gu = np.abs((u % pitch_u) - pitch_u / 2) > pitch_u / 2 - pitch_u / 50
    gv = np.abs((v % pitch_v) - pitch_v / 2) > pitch_v / 2 - pitch_v / 50
    return np.where(gu | gv, 120.0, 200.0)


INTR = ft.FisheyeIntrinsics(
    fx=584.0,
    fy=588.0,
    cx=640.0,
    cy=360.0,
    k=(-0.055, -0.007, 0.0016, -0.001),
    width_px=1280,
    height_px=720,
)


def look_down_pose(height: float, pitch_down_deg: float) -> FloatArray:
    """camera_to_world for a camera at (0, 0, height) looking along +x, tilted down."""
    t = math.radians(pitch_down_deg)
    forward = np.array([math.cos(t), 0.0, -math.sin(t)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(forward, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = right, down, forward
    m[:3, 3] = [0.0, 0.0, height]
    return m


def render_fisheye_floor(
    pose: FloatArray, *, pitch: float, angle_deg: float
) -> NDArray[np.uint8]:
    """Ray-trace the tiled plane z = 0 into the fisheye image; sky is mid-grey."""
    u, v = np.meshgrid(
        np.arange(INTR.width_px, dtype=np.float64),
        np.arange(INTR.height_px, dtype=np.float64),
    )
    # Invert the fisheye radius by Newton's method (cv2.fisheye.undistortPoints
    # is inaccurate near the edge of a wide field of view).
    xd = (u.ravel() - INTR.cx) / INTR.fx
    yd = (v.ravel() - INTR.cy) / INTR.fy
    theta_d = np.hypot(xd, yd)
    k1, k2, k3, k4 = INTR.k
    theta = theta_d.copy()
    for _ in range(30):
        t2 = theta * theta
        f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
        df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
        theta = theta - f / df
    scale = np.where(theta_d > 1e-12, np.tan(theta) / np.maximum(theta_d, 1e-12), 1.0)
    norm = np.column_stack([xd * scale, yd * scale])
    rays = np.column_stack([norm, np.ones(len(norm))]) @ pose[:3, :3].T
    origin = pose[:3, 3]
    hits = rays[:, 2] < -1e-6
    s = np.where(hits, -origin[2] / np.where(hits, rays[:, 2], -1.0), 0.0)
    x = origin[0] + s * rays[:, 0]
    y = origin[1] + s * rays[:, 1]
    img = np.where(
        hits,
        tile_intensity(x, y, pitch_u=pitch, pitch_v=pitch, angle_deg=angle_deg),
        160.0,
    )
    return img.reshape(INTR.height_px, INTR.width_px).astype(np.uint8)


class GridEstimatorTest(unittest.TestCase):
    def test_cloud_raster_recovers_square_pitch(self) -> None:
        rng = np.random.default_rng(1)
        xy = rng.uniform(0.0, 2.4, size=(400_000, 2))
        val = tile_intensity(
            xy[:, 0], xy[:, 1], pitch_u=0.337, pitch_v=0.337, angle_deg=23.0
        )
        val = val + rng.normal(0.0, 15.0, len(val))
        raster = ft.rasterize_floor_points(xy, val, cell=0.01)
        g = ft.measure_grid(raster, min_pitch=0.12, max_pitch=0.75)
        assert g is not None
        # 1% tolerance: the periodogram is sampled every 0.8% in pitch and
        # interpolated; 2.4 units span ~7 periods.
        self.assertAlmostEqual(g.a.pitch, 0.337, delta=0.337 * 0.01)
        self.assertAlmostEqual(g.b.pitch, 0.337, delta=0.337 * 0.01)
        axis_angles = sorted([g.a.angle_deg % 90.0, g.b.angle_deg % 90.0])
        self.assertAlmostEqual(axis_angles[0], 23.0, delta=1.0)
        self.assertGreater(min(g.a.strength, g.b.strength), 0.7)

    def test_rectangular_tiles_give_two_pitches_not_harmonics(self) -> None:
        rng = np.random.default_rng(2)
        xy = rng.uniform(0.0, 3.0, size=(500_000, 2))
        val = tile_intensity(
            xy[:, 0], xy[:, 1], pitch_u=0.45, pitch_v=0.225, angle_deg=0.0
        )
        g = ft.measure_grid(
            ft.rasterize_floor_points(xy, val, cell=0.01),
            min_pitch=0.12,
            max_pitch=0.75,
        )
        assert g is not None
        small, large = sorted([g.a.pitch, g.b.pitch])
        self.assertAlmostEqual(small, 0.225, delta=0.225 * 0.02)
        self.assertAlmostEqual(large, 0.45, delta=0.45 * 0.02)

    def test_featureless_floor_is_weak(self) -> None:
        rng = np.random.default_rng(3)
        xy = rng.uniform(0.0, 2.4, size=(200_000, 2))
        val = 180.0 + rng.normal(0.0, 15.0, len(xy))
        g = ft.measure_grid(
            ft.rasterize_floor_points(xy, val, cell=0.01),
            min_pitch=0.12,
            max_pitch=0.75,
        )
        assert g is not None
        self.assertLess(max(g.a.strength, g.b.strength), 0.5)


class FisheyeWarpTest(unittest.TestCase):
    def test_projection_matches_opencv(self) -> None:
        pts = np.array([[0.1, -0.2, 1.0], [0.8, 0.3, 0.9], [-1.2, 0.5, 0.6]])
        u, v, ok = ft.project_fisheye(INTR, pts)
        k_mat = np.array(
            [[INTR.fx, 0, INTR.cx], [0, INTR.fy, INTR.cy], [0, 0, 1]], np.float64
        )
        ref, _ = cv2.fisheye.projectPoints(
            pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k_mat, np.array(INTR.k)
        )
        ref = np.asarray(ref, np.float64).reshape(-1, 2)
        np.testing.assert_allclose(np.column_stack([u, v]), ref, atol=1e-6)
        self.assertTrue(bool(ok[0]))

    def test_warped_fisheye_image_recovers_pitch(self) -> None:
        height, pitch = (
            0.62,
            0.337,
        )  # mono-like camera height; 0.6 m tile at 1.78 m/unit
        pose = look_down_pose(height, 35.0)
        img = render_fisheye_floor(pose, pitch=pitch, angle_deg=12.0)
        raster = ft.warp_image_to_floor(
            img,
            pose,
            INTR,
            centre_xy=(1.8 * height, 0.0),
            half_extent=1.5 * height,
            cell=height / 200,
            image_blur_px=1.0,
        )
        self.assertGreater(float(raster.valid.mean()), 0.3)
        g = ft.measure_grid(raster, min_pitch=0.12, max_pitch=0.75)
        assert g is not None
        # 2%: the patch spans ~5 periods and resolution falls off with distance.
        self.assertAlmostEqual(g.a.pitch, pitch, delta=pitch * 0.02)
        self.assertAlmostEqual(g.b.pitch, pitch, delta=pitch * 0.02)

    def test_wall_hides_the_floor_behind_it(self) -> None:
        raster = ft.FloorRaster(
            np.zeros((40, 40)), np.ones((40, 40), bool), 0.05, 0.0, -1.0
        )
        wall = np.array(
            [
                [1.0, y, z]
                for y in np.arange(-1.0, 1.0, 0.01)
                for z in np.arange(0.2, 1.5, 0.02)
            ]
        )
        occ = ft.occupancy_from_points(
            wall, cell=0.03, z_min=0.1, z_max=2.0, min_points=1
        )
        seen = ft.visible_floor_mask(raster, np.array([0.0, 0.0, 0.7]), occ)
        x = raster.x0 + (np.arange(40) + 0.5) * raster.cell
        self.assertTrue(bool(seen[:, x < 0.9].all()))
        self.assertFalse(bool(seen[:, x > 1.1].any()))


class ClusteringTest(unittest.TestCase):
    def test_consistent_pitches_cluster_and_noise_does_not(self) -> None:
        grid = [ft.Sample("f", 0.34, 0.345, 0.0, 90.0, 0.8, 0.8) for _ in range(10)]
        c = ft.pitch_clustering(grid, 0.12, 0.75)
        self.assertEqual(c["densest_count"], 20)
        noise_p = np.exp(np.linspace(math.log(0.12), math.log(0.75), 20))
        noise = [
            ft.Sample("f", float(a), float(a), 0.0, 90.0, 0.4, 0.4)
            for a in noise_p[::2]
        ]
        n = ft.pitch_clustering(noise, 0.12, 0.75)
        self.assertLess(int(n["densest_count"] or 0), 8)


class CandidateTest(unittest.TestCase):
    def test_sixty_cm_tile_at_prior_scale(self) -> None:
        rows = {r["tile_m"]: r for r in ft.candidate_table(0.6 / 1.78)}
        self.assertEqual(rows[0.6]["m_per_unit"], 1.78)
        self.assertTrue(rows[0.6]["in_prior_95"])
        self.assertFalse(rows[0.3]["in_prior_95"])


if __name__ == "__main__":
    unittest.main()
