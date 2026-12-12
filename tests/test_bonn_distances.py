from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from scripts.benchmark.bonn_distances import (
    Box,
    FeatureSpec,
    FeatureSpecError,
    PlaneFit,
    corner_point,
    fit_plane,
    in_box,
    laser_points_in_boxes,
    main,
    measure_distances,
    parse_features,
    plane_separation_m,
    read_map_xyz,
)

FEATURES = Path(__file__).parents[1] / "scripts/benchmark/bonn_distance_features.json"
FIT = {
    "laser_stride": 1,
    "ransac_threshold_m": 0.02,
    "ransac_iterations": 200,
    "ransac_max_points": 20000,
    "refit_rounds": 2,
    "seed": 0,
    "min_inliers": 200,
    "min_inlier_fraction": 0.25,
    "max_normal_angle_to_laser_deg": 10.0,
    "max_pair_angle_deg": 10.0,
    "max_corner_condition": 10.0,
}
MM = 0.001


def plane_points(
    rng: np.random.Generator,
    *,
    origin: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    count: int = 4000,
    noise_m: float = 0.002,
) -> NDArray[np.float64]:
    """Points on the parallelogram origin + s*u + t*v (s, t in [0, 1]) with normal noise."""
    s, t = rng.random((count, 1)), rng.random((count, 1))
    normal = np.cross(u, v)
    normal = normal / np.linalg.norm(normal)
    offsets = rng.normal(0.0, noise_m, (count, 1))
    return np.array(origin) + s * np.array(u) + t * np.array(v) + offsets * normal


def room(
    rng: np.random.Generator, *, width_m: float, depth_m: float, scale: float = 1.0
) -> NDArray[np.float64]:
    """Floor y=0, walls x=0 and x=width, back wall z=-depth, a desk top at y=0.75; then scaled."""
    parts = [
        plane_points(
            rng,
            origin=(0.2, 0.0, -depth_m + 0.2),
            u=(width_m - 0.4, 0, 0),
            v=(0, 0, depth_m - 0.4),
        ),
        plane_points(
            rng,
            origin=(0.0, 0.2, -depth_m + 0.2),
            u=(0, 2.0, 0),
            v=(0, 0, depth_m - 0.4),
        ),
        plane_points(
            rng,
            origin=(width_m, 0.2, -depth_m + 0.2),
            u=(0, 2.0, 0),
            v=(0, 0, depth_m - 0.4),
        ),
        plane_points(
            rng, origin=(0.2, 0.2, -depth_m), u=(width_m - 0.4, 0, 0), v=(0, 2.0, 0)
        ),
        plane_points(
            rng, origin=(1.0, 0.75, -depth_m + 0.2), u=(1.0, 0, 0), v=(0, 0, 0.6)
        ),
    ]
    return np.concatenate(parts) * scale


ROOM_W, ROOM_D = 5.3, 4.0


def room_spec(*, distances: list[dict[str, object]]) -> dict[str, object]:
    t = 0.10
    return {
        "fit": FIT,
        "planes": {
            "floor": {"box": [[0.3, -t, -3.7], [5.0, t, -0.3]]},
            "left_wall": {"box": [[-t, 0.3, -3.7], [t, 2.1, -0.3]]},
            "right_wall": {"box": [[ROOM_W - t, 0.3, -3.7], [ROOM_W + t, 2.1, -0.3]]},
            "back_wall": {"box": [[0.3, 0.3, -ROOM_D - t], [5.0, 2.1, -ROOM_D + t]]},
            "desk": {"box": [[1.1, 0.65, -3.7], [1.9, 0.85, -3.3]]},
        },
        "corners": {
            "A": ["floor", "left_wall", "back_wall"],
            "B": ["floor", "right_wall", "back_wall"],
        },
        "distances": distances,
    }


def boxes_points(
    spec: FeatureSpec, cloud: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    return {name: cloud[in_box(cloud, box)] for name, box in spec.planes.items()}


def fitted(normal: tuple[float, float, float], offset_m: float) -> PlaneFit:
    length = math.sqrt(sum(c * c for c in normal))
    unit = (normal[0] / length, normal[1] / length, normal[2] / length)
    return PlaneFit(
        normal=unit, offset_m=offset_m, rms_m=0.0, inliers=1000, points_in_box=1000
    )


class PlaneFitTests(unittest.TestCase):
    def test_ransac_ignores_outliers_and_recovers_tilted_plane(self) -> None:
        rng = np.random.default_rng(1)
        normal = np.array([0.1, 1.0, 0.05])
        normal /= np.linalg.norm(normal)
        u = np.cross(normal, [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        inliers = plane_points(
            rng, origin=tuple(normal * 0.7), u=tuple(u * 2), v=tuple(v * 2), count=3000
        )
        clutter = rng.uniform(-1.0, 3.0, (1500, 3))
        fit = fit_plane(
            np.concatenate([inliers, clutter]),
            threshold_m=0.01,
            iterations=300,
            max_points=2000,
            refit_rounds=2,
            seed=0,
        )
        assert fit is not None
        self.assertGreater(
            float(np.dot(fit.normal, normal)), math.cos(math.radians(0.2))
        )
        self.assertAlmostEqual(fit.offset_m, 0.7, delta=MM)
        self.assertGreaterEqual(fit.inliers, 3000)
        self.assertLess(
            fit.inliers, 3000 + 200
        )  # few clutter points fall in the 1 cm slab
        self.assertAlmostEqual(fit.rms_m, 0.002, delta=0.0005)
        self.assertGreater(
            fit.normal[1], 0
        )  # canonical sign: largest component positive

    def test_too_few_points_returns_none(self) -> None:
        self.assertIsNone(
            fit_plane(
                np.zeros((2, 3)),
                threshold_m=0.01,
                iterations=10,
                max_points=10,
                refit_rounds=1,
                seed=0,
            )
        )

    def test_collinear_points_return_none(self) -> None:
        line = np.column_stack([np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)])
        self.assertIsNone(
            fit_plane(
                line,
                threshold_m=0.01,
                iterations=50,
                max_points=100,
                refit_rounds=1,
                seed=0,
            )
        )


class GeometryTests(unittest.TestCase):
    def test_parallel_separation_is_anchor_independent(self) -> None:
        a, b = fitted((0.3, 0.0, 1.0), -1.25), fitted((-0.3, 0.0, -1.0), -4.0)
        for anchor in ((0.0, 0.0, 0.0), (10.0, -3.0, 7.0)):
            self.assertAlmostEqual(plane_separation_m(a, b, anchor), 5.25, delta=1e-9)

    def test_tilted_pair_is_measured_at_the_anchor(self) -> None:
        # Floor y=0 and a plane tilted 2 deg about z through (0, 0.75, 0): at x=1 the
        # gap along the mean normal is close to 0.75 + tan(2 deg).
        tilt = math.radians(2.0)
        top = fitted((-math.sin(tilt), math.cos(tilt), 0.0), 0.75 * math.cos(tilt))
        floor = fitted((0.0, 1.0, 0.0), 0.0)
        at_origin = plane_separation_m(floor, top, (0.0, 0.4, 0.0))
        at_one = plane_separation_m(floor, top, (1.0, 0.4, 0.0))
        self.assertAlmostEqual(at_origin, 0.75, delta=MM)
        self.assertAlmostEqual(at_one - at_origin, math.tan(tilt), delta=MM)

    def test_corner_of_three_orthogonal_planes(self) -> None:
        xyz, condition = corner_point(
            [fitted((1, 0, 0), -2.786), fitted((0, 1, 0), 0.0), fitted((0, 0, 1), -5.0)]
        )
        np.testing.assert_allclose(xyz, (-2.786, 0.0, -5.0), atol=1e-12)
        self.assertAlmostEqual(condition, 1.0)

    def test_degenerate_corner_reports_infinite_condition(self) -> None:
        xyz, condition = corner_point(
            [fitted((1, 0, 0), 0.0), fitted((1, 0, 0), 1.0), fitted((0, 0, 1), 0.0)]
        )
        self.assertFalse(math.isfinite(condition))
        self.assertTrue(all(math.isnan(c) for c in xyz))


class MeasureDistancesTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.laser = room(rng, width_m=ROOM_W, depth_m=ROOM_D)
        self.map = room(rng, width_m=ROOM_W, depth_m=ROOM_D, scale=0.99)

    def run_spec(
        self,
        distances: list[dict[str, object]],
        *,
        before: NDArray[np.float64] | None = None,
    ) -> list[dict[str, object]]:
        spec = parse_features(room_spec(distances=distances))
        result = measure_distances(
            spec,
            boxes_points(spec, self.laser),
            {
                "before": boxes_points(spec, self.map if before is None else before),
                "after": boxes_points(spec, self.map),
            },
        )
        rows = result["distances"]
        assert isinstance(rows, list)
        return [row for row in rows if isinstance(row, dict)]  # pyright: ignore[reportUnknownVariableType]

    def test_recovers_known_separations_and_scale_error(self) -> None:
        rows = self.run_spec(
            [
                {
                    "id": "W",
                    "kind": "plane_separation",
                    "a": {"feature": "left_wall", "map": "before"},
                    "b": {"feature": "right_wall", "map": "after"},
                    "anchor_xyz_m": [2.65, 1.0, -2.0],
                },
                {
                    "id": "H",
                    "kind": "plane_separation",
                    "a": {"feature": "floor", "map": "after"},
                    "b": {"feature": "desk", "map": "after"},
                    "anchor_xyz_m": [1.5, 0.75, -3.5],
                },
                {
                    "id": "C",
                    "kind": "corner_corner",
                    "a": {"feature": "A", "map": "before"},
                    "b": {"feature": "B", "map": "after"},
                },
            ]
        )
        by_id = {row["id"]: row for row in rows}
        expected = {"W": ROOM_W, "H": 0.75, "C": ROOM_W}
        for key, laser_m in expected.items():
            row = by_id[key]
            self.assertEqual(row["status"], "ok", row)
            self.assertAlmostEqual(float(str(row["laser_m"])), laser_m, delta=MM)
            self.assertAlmostEqual(float(str(row["map_m"])), laser_m * 0.99, delta=MM)
            self.assertAlmostEqual(
                float(str(row["signed_error_cm"])), -laser_m, delta=0.1
            )
            self.assertAlmostEqual(
                float(str(row["relative_error_pct"])), -1.0, delta=0.05
            )
        self.assertIs(by_id["W"]["cross_map"], True)
        self.assertIs(by_id["H"]["cross_map"], False)

    def test_poorly_supported_map_plane_blocks_its_distance(self) -> None:
        sparse_left = self.map[
            ~in_box(self.map, Box((-0.1, 0.3, -3.7), (0.1, 2.1, -0.3)))
        ]
        sparse_left = np.concatenate(
            [
                sparse_left,
                plane_points(
                    np.random.default_rng(3),
                    origin=(0, 1, -2),
                    u=(0, 0.2, 0),
                    v=(0, 0, 0.2),
                    count=50,
                ),
            ]
        )
        rows = self.run_spec(
            [
                {
                    "id": "W",
                    "kind": "plane_separation",
                    "a": {"feature": "left_wall", "map": "before"},
                    "b": {"feature": "right_wall", "map": "after"},
                    "anchor_xyz_m": [2.65, 1.0, -2.0],
                },
                {
                    "id": "C",
                    "kind": "corner_corner",
                    "a": {"feature": "A", "map": "before"},
                    "b": {"feature": "B", "map": "after"},
                },
            ],
            before=sparse_left,
        )
        for row in rows:
            self.assertEqual(row["status"], "blocked")
            self.assertNotIn("map_m", row)
            self.assertIn("before map left_wall: 50 inliers < 200", str(row["reasons"]))

    def test_non_parallel_pair_is_blocked(self) -> None:
        rows = self.run_spec(
            [
                {
                    "id": "X",
                    "kind": "plane_separation",
                    "a": {"feature": "left_wall", "map": "after"},
                    "b": {"feature": "back_wall", "map": "after"},
                    "anchor_xyz_m": [1.0, 1.0, -2.0],
                }
            ]
        )
        self.assertEqual(rows[0]["status"], "blocked")
        self.assertIn("from parallel", str(rows[0]["reasons"]))

    def test_rotated_map_plane_is_poorly_supported(self) -> None:
        rng = np.random.default_rng(5)
        keep = ~in_box(self.map, Box((0.3, 0.65, -3.7), (1.9, 0.85, -3.3)))
        tilted_desk = plane_points(
            rng, origin=(1.1, 0.66, -3.7), u=(0.8, 0.18, 0), v=(0, 0, 0.4)
        )
        rows = self.run_spec(
            [
                {
                    "id": "H",
                    "kind": "plane_separation",
                    "a": {"feature": "floor", "map": "before"},
                    "b": {"feature": "desk", "map": "before"},
                    "anchor_xyz_m": [1.5, 0.75, -3.5],
                }
            ],
            before=np.concatenate([self.map[keep], tilted_desk]),
        )
        self.assertEqual(rows[0]["status"], "blocked")
        self.assertIn("deg from laser", str(rows[0]["reasons"]))


class FeatureFileTests(unittest.TestCase):
    def test_committed_features_parse(self) -> None:
        spec = parse_features(json.loads(FEATURES.read_text(encoding="utf-8")))
        self.assertGreaterEqual(len(spec.distances), 3)
        self.assertIn("A_floor_left_back", spec.corners)

    def test_rejects_unknown_plane_and_bad_map(self) -> None:
        bad_corner = room_spec(distances=[])
        bad_corner["corners"] = {"A": ["floor", "left_wall", "ceiling"]}
        with self.assertRaisesRegex(FeatureSpecError, "corners.A"):
            parse_features(bad_corner)
        bad_map = room_spec(
            distances=[
                {
                    "id": "W",
                    "kind": "plane_separation",
                    "a": {"feature": "floor", "map": "during"},
                    "b": {"feature": "desk", "map": "after"},
                    "anchor_xyz_m": [0, 0, 0],
                }
            ]
        )
        with self.assertRaisesRegex(FeatureSpecError, r"distances\[0\]\.a\.map"):
            parse_features(bad_map)

    def test_rejects_inverted_box(self) -> None:
        spec = room_spec(distances=[])
        spec["planes"] = {"floor": {"box": [[1, 0, 0], [0, 1, 1]]}}
        with self.assertRaisesRegex(FeatureSpecError, "planes.floor.box"):
            parse_features(spec)


class FileInputTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_ply(self, path: Path, xyz: NDArray[np.float64]) -> None:
        records = np.zeros(
            len(xyz),
            dtype=[
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("support", "<u2"),
            ],
        )
        records["x"], records["y"], records["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty ushort support\nend_header\n"
        )
        path.write_bytes(header.encode("ascii") + records.tobytes())

    def test_ply_reader_and_laser_stride(self) -> None:
        xyz = np.arange(30, dtype=np.float64).reshape(10, 3) / 10
        self.write_ply(self.root / "cloud.ply", xyz)
        np.testing.assert_allclose(
            read_map_xyz(self.root / "cloud.ply"), xyz, atol=1e-6
        )
        np.save(self.root / "laser.npy", xyz.astype(np.float32))
        got = laser_points_in_boxes(
            self.root / "laser.npy", {"all": Box((-1, -1, -1), (9, 9, 9))}, stride=3
        )
        np.testing.assert_allclose(got["all"], xyz[::3], atol=1e-6)

    def test_cli_writes_distances(self) -> None:
        rng = np.random.default_rng(11)
        laser = room(rng, width_m=ROOM_W, depth_m=ROOM_D)
        np.save(self.root / "laser.npy", laser.astype(np.float32))
        self.write_ply(
            self.root / "before.ply", room(rng, width_m=ROOM_W, depth_m=ROOM_D)
        )
        self.write_ply(
            self.root / "after.ply", room(rng, width_m=ROOM_W, depth_m=ROOM_D)
        )
        spec = room_spec(
            distances=[
                {
                    "id": "C",
                    "kind": "corner_corner",
                    "a": {"feature": "A", "map": "before"},
                    "b": {"feature": "B", "map": "after"},
                }
            ]
        )
        (self.root / "features.json").write_text(json.dumps(spec), encoding="utf-8")
        output = self.root / "out" / "distances.json"
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(
                [
                    "--laser-xyz", str(self.root / "laser.npy"),
                    "--before-map", str(self.root / "before.ply"),
                    "--after-map", str(self.root / "after.ply"),
                    "--features", str(self.root / "features.json"),
                    "--output", str(output),
                ]
            )  # fmt: skip
        self.assertEqual(code, 0)
        row = json.loads(output.read_text(encoding="utf-8"))["distances"][0]
        self.assertEqual(row["status"], "ok")
        self.assertAlmostEqual(row["laser_m"], ROOM_W, delta=MM)
        self.assertAlmostEqual(row["signed_error_cm"], 0.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
