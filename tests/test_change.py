"""Synthetic two-walk change detection through the ``python -m ordo change`` CLI.

The scene is ray-cast from known cameras, so every expected outcome is fixed
by construction: walk 2's native world is walk 1's world under a known rigid
transform; one box moves 0.8 m, one bin is removed in a region walk 2 looks
at, one cart is added, and a chair sits where walk 2 never looks. Walk 2's
world is also Z-up, unlike walk 1's Y-up world.
"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ordo.change import ChangeInputError, detect_changes
from ordo.visibility import VisibilityModel
from ordo.walk_outputs import (
    CameraFrame,
    PinholeCamera,
    WalkOutputError,
    read_inventory,
    read_walk_map,
)

type Box = tuple[tuple[float, float, float], tuple[float, float, float]]

ROOM: Box = ((0.0, 0.0, 0.0), (8.0, 2.5, 5.0))
STATIC: dict[str, tuple[str, Box]] = {
    "cabinet-1": ("cabinet", ((0.2, 0.0, 0.2), (0.8, 1.8, 1.0))),
    "table-1": ("table", ((3.0, 0.0, 2.0), (4.5, 0.75, 3.0))),
    "shelf-1": ("shelf", ((0.0, 0.0, 2.6), (0.4, 1.6, 3.6))),
    "chair-1": ("chair", ((7.0, 0.0, 2.0), (7.5, 0.9, 2.5))),
}
BOX_WALK1: Box = ((2.0, 0.0, 3.8), (2.5, 0.5, 4.3))
BOX_WALK2: Box = ((2.0, 0.0, 3.0), (2.5, 0.5, 3.5))
BIN: Box = ((1.0, 0.0, 4.2), (1.4, 0.6, 4.6))
CART: Box = ((1.5, 0.0, 1.5), (2.0, 0.9, 2.0))

TRUE_YAW_DEG = 37.0
TRUE_TRANSLATION_M = (1.3, 0.2, -2.1)
WIDTH, HEIGHT = 64, 48
FX = FY = 44.6
CX, CY = 32.0, 24.0


def _transform(
    yaw_deg: float, translation: tuple[float, float, float]
) -> NDArray[np.float64]:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    matrix = np.eye(4)
    matrix[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    matrix[:3, 3] = translation
    return matrix


def _camera(
    position: tuple[float, float, float], heading_deg: float
) -> NDArray[np.float64]:
    pitch = math.radians(-20)
    h = math.radians(heading_deg)
    forward = np.array(
        [math.cos(h) * math.cos(pitch), math.sin(pitch), math.sin(h) * math.cos(pitch)]
    )
    right = np.cross(np.array([0.0, -1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, down, forward])
    pose[:3, 3] = position
    return pose


def _render(
    poses: list[NDArray[np.float64]], boxes: dict[str, Box], rng: np.random.Generator
) -> tuple[NDArray[np.float64], dict[str, list[int]]]:
    """Ray-cast room interior plus boxes; return points and per-box seeing frames."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    rays_cam = np.column_stack(
        [(u.ravel() - CX) / FX, (v.ravel() - CY) / FY, np.ones(u.size)]
    )
    clouds: list[NDArray[np.float64]] = []
    seen: dict[str, list[int]] = {name: [] for name in boxes}
    names = list(boxes)
    for index, pose in enumerate(poses):
        origin = pose[:3, 3]
        directions = rays_cam @ pose[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / directions
            low, high = np.array(ROOM[0]), np.array(ROOM[1])
            t1, t2 = (low - origin) * inv, (high - origin) * inv
            best = np.maximum(t1, t2).min(axis=1)
            hit = np.full(len(directions), -1)
            for k, name in enumerate(names):
                lo, hi = np.array(boxes[name][0]), np.array(boxes[name][1])
                a, b = (lo - origin) * inv, (hi - origin) * inv
                near = np.minimum(a, b).max(axis=1)
                far = np.maximum(a, b).min(axis=1)
                ok = (near <= far) & (near > 0) & (near < best)
                best = np.where(ok, near, best)
                hit = np.where(ok, k, hit)
        keep = best < 8.0
        for k, name in enumerate(names):
            if np.count_nonzero(hit[keep] == k) > 5:
                seen[name].append(index)
        depth = best[keep] * rays_cam[keep, 2]
        points = origin + directions[keep] * best[keep, None]
        points += (
            directions[keep]
            / np.linalg.norm(directions[keep], axis=1)[:, None]
            * rng.normal(0, 0.003 * depth[:, None])
        )
        clouds.append(points)
    return np.concatenate(clouds), seen


def _write_walk(
    root: Path,
    name: str,
    *,
    poses: list[NDArray[np.float64]],
    boxes: dict[str, Box],
    classes: dict[str, str],
    world_from_true: NDArray[np.float64],
    rng: np.random.Generator,
    units_per_metre: float = 1.0,
) -> tuple[Path, Path]:
    points, seen = _render(poses, boxes, rng)
    points = points @ world_from_true[:3, :3].T + world_from_true[:3, 3]
    points *= units_per_metre
    map_dir, objects_dir = root / f"{name}-map", root / f"{name}-objects"
    map_dir.mkdir()
    objects_dir.mkdir()
    with (map_dir / "cloud.ply").open("wb") as stream:
        stream.write(
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode()
        )
        table = np.zeros(
            len(points),
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("c", "u1", 3)],
        )
        table["x"], table["y"], table["z"] = points.T
        stream.write(table.tobytes())
    frames: list[dict[str, object]] = []
    for i, pose in enumerate(poses):
        moved = world_from_true @ pose
        moved[:3, 3] *= units_per_metre
        frames.append({"frame_id": f"{i:06d}", "camera_to_world": moved.tolist()})
    intrinsics = {
        "fx": FX,
        "fy": FY,
        "cx": CX,
        "cy": CY,
        "width": WIDTH,
        "height": HEIGHT,
    }
    (map_dir / "trajectory.json").write_text(
        json.dumps({"intrinsics": intrinsics, "frames": frames})
    )
    instances: list[dict[str, object]] = []
    for instance_id, (low, high) in boxes.items():
        if not seen[instance_id]:
            continue  # a detector cannot report what the walk never saw
        corners = (
            np.array([low, high]) @ world_from_true[:3, :3].T + world_from_true[:3, 3]
        ) * units_per_metre
        centroid = (
            (np.add(low, high) / 2) @ world_from_true[:3, :3].T + world_from_true[:3, 3]
        ) * units_per_metre
        instances.append(
            {
                "instance_id": instance_id,
                "class": classes[instance_id],
                "centroid_m": centroid.tolist(),
                "aabb_m": {
                    "min": corners.min(axis=0).tolist(),
                    "max": corners.max(axis=0).tolist(),
                },
                "frame_ids": [f"{i:06d}" for i in seen[instance_id][:5]],
                "evidence_frames": [
                    f"evidence/{instance_id}-{i:06d}.jpg" for i in seen[instance_id][:2]
                ],
            }
        )
    (objects_dir / "inventory.json").write_text(json.dumps({"instances": instances}))
    return map_dir, objects_dir


def _run_change(
    walk1: tuple[Path, Path], walk2: tuple[Path, Path], output: Path, *flags: str
) -> tuple[Any, str]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ordo",
            "change",
            "--walk1",
            str(walk1[0]),
            "--objects1",
            str(walk1[1]),
            "--walk2",
            str(walk2[0]),
            "--objects2",
            str(walk2[1]),
            "--output",
            str(output),
            *flags,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    report = json.loads((output / "change_report.json").read_text())
    return report, (output / "change_report.md").read_text()


def _find(report: Any, instance_id: str) -> Any:  # noqa: ANN401 -- decoded JSON
    for change in report["objects"]:
        for walk in ("walk1", "walk2"):
            record = change[walk]
            if record is not None and record["instance_id"] == instance_id:
                return change
    raise AssertionError(f"{instance_id} not in report")


class SyntheticChangeTest(unittest.TestCase):
    report: Any  # decoded JSON report under test; fields are asserted below
    temp: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        rng = np.random.default_rng(7)
        classes = {name: cls_name for name, (cls_name, _) in STATIC.items()}
        classes |= {"box-1": "box", "bin-1": "bin", "cart-1": "cart"}
        static = {name: box for name, (_, box) in STATIC.items()}
        walk1_poses = [
            _camera((x, 1.4, z), heading)
            for x in (1.5, 3.0, 4.5, 6.0)
            for z in (1.3, 3.7)
            for heading in range(0, 360, 30)
        ]
        # Walk 2 stays in x <= 3.5 and never faces +X, so the chair is unseen.
        walk2_poses = [
            _camera((x, 1.4, z), heading)
            for x in (1.5, 2.5, 3.5)
            for z in (1.3, 2.5, 3.7)
            for heading in range(100, 261, 20)
        ]
        # Walk 2's native world is Z-up (rotated 90 deg about X) as well as
        # yawed and shifted, so the up axis must be estimated, not assumed.
        z_up_to_y_up = np.eye(4)
        z_up_to_y_up[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        cls.true = _transform(TRUE_YAW_DEG, TRUE_TRANSLATION_M) @ z_up_to_y_up
        walk1 = _write_walk(
            root,
            "walk1",
            poses=walk1_poses,
            boxes=static | {"box-1": BOX_WALK1, "bin-1": BIN},
            classes=classes,
            world_from_true=np.eye(4),
            rng=rng,
        )
        walk2 = _write_walk(
            root,
            "walk2",
            poses=walk2_poses,
            boxes=static | {"box-1": BOX_WALK2, "cart-1": CART},
            classes=classes,
            world_from_true=np.linalg.inv(cls.true),
            rng=rng,
        )
        cls.report, cls.markdown = _run_change(walk1, walk2, root / "out")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def _status(self, instance_id: str) -> Any:  # noqa: ANN401 -- decoded JSON
        objects = self.report["objects"]
        for change in objects:
            for walk in ("walk1", "walk2"):
                record = change[walk]
                if record is not None and record["instance_id"] == instance_id:
                    return change
        raise AssertionError(f"{instance_id} not in report")

    def test_recovers_known_rigid_transform(self) -> None:
        registration = self.report["registration"]
        recovered = np.array(registration["transform_walk2_to_walk1"])
        error = np.linalg.inv(self.true) @ recovered
        angle = math.degrees(
            math.acos(np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1))
        )
        # 0.5 deg / 3 cm: ICP on 5 cm voxels with 3 mm/m synthetic depth noise.
        self.assertLess(angle, 0.5)
        self.assertLess(np.linalg.norm(recovered[:3, 3] - self.true[:3, 3]), 0.03)
        self.assertEqual(registration["status"], "pass")
        up = registration["estimated_up"]
        self.assertGreater(np.dot(up["walk1"], [0, 1, 0]), 0.999)
        self.assertGreater(np.dot(up["walk2"], [0, 0, 1]), 0.999)
        self.assertLess(registration["uncertainty_cm"], 5.0)
        for fold in registration["held_out"]["folds"]:
            self.assertGreater(fold["held_out_points"], 100)

    def test_moved_box_is_moved_with_displacement(self) -> None:
        change = self._status("box-1")
        self.assertEqual(change["status"], "moved")
        displacement = change["displacement_cm"]
        assert isinstance(displacement, float)
        self.assertAlmostEqual(displacement, 80.0, delta=3.0)

    def test_static_objects_unchanged(self) -> None:
        for instance_id in ("cabinet-1", "table-1"):
            self.assertEqual(
                self._status(instance_id)["status"], "unchanged", instance_id
            )

    def test_removed_bin_in_observed_region_is_missing(self) -> None:
        change = self._status("bin-1")
        self.assertEqual(change["status"], "missing")
        self.assertGreaterEqual(len(change["observed_by_other_walk_frame_ids"]), 3)

    def test_unseen_chair_is_not_observed_not_missing(self) -> None:
        self.assertEqual(self._status("chair-1")["status"], "not_observed")

    def test_cart_is_added(self) -> None:
        self.assertEqual(self._status("cart-1")["status"], "added")

    def test_geometry_diff_finds_removed_bin_volume(self) -> None:
        geometry = self.report["geometry_changes"]
        bin_centre = np.add(*BIN) / 2
        disappeared = [
            c for c in geometry["clusters"] if c["kind"] == "disappeared_since_walk1"
        ]
        distances = [
            np.linalg.norm(np.array(c["centroid_m"]) - bin_centre) for c in disappeared
        ]
        self.assertTrue(distances and min(distances) < 0.3, distances)
        chair_centre = np.add(*STATIC["chair-1"][1]) / 2
        for cluster in geometry["clusters"]:
            self.assertGreater(
                np.linalg.norm(np.array(cluster["centroid_m"]) - chair_centre), 0.5
            )

    def test_report_records_frozen_thresholds_and_evidence(self) -> None:
        thresholds = self.report["thresholds"]
        self.assertEqual(thresholds["move_k"], 3.0)
        self.assertEqual(thresholds["min_move_cm"], 15.0)
        walk1 = self._status("box-1")["walk1"]
        self.assertTrue(walk1["evidence_frames"][0].endswith(".jpg"))
        self.assertIn("## Registration", self.markdown)


class AdapterTest(unittest.TestCase):
    def test_csv_trajectory_ascii_ply_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "points.ply").write_text(
                "ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\n"
                "property double y\nproperty double z\nend_header\n0 1 2\n3 4 5\n"
            )
            (root / "trajectory.csv").write_text(
                "timestamp,frame,x,y,z,qx,qy,qz,qw\n0.0,000007,1,2,3,0,0,0,1\n"
            )
            walk = read_walk_map(root)
            self.assertEqual(walk.points_m.tolist(), [[0, 1, 2], [3, 4, 5]])
            self.assertEqual(walk.frames[0].frame_id, "000007")
            self.assertEqual(walk.frames[0].camera_to_world[:3, 3].tolist(), [1, 2, 3])
            self.assertTrue(walk.used_default_intrinsics)
            (root / "inventory.json").write_text(
                json.dumps(
                    [{"id": 3, "label": "door", "centroid": [1, 2, 3], "frames": [12]}]
                )
            )
            (instance,) = read_inventory(root)
            self.assertEqual((instance.instance_id, instance.class_name), ("3", "door"))
            self.assertEqual(instance.frame_ids, ("000012",))

    def test_ordo_map_ledger_poses_take_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "cloud.ply").write_text(
                "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                "property float y\nproperty float z\nend_header\n0 0 0\n"
            )
            # Position-only, as ordo map writes it: must not be used for poses.
            (root / "trajectory.csv").write_text("frame_id,timestamp_s,x_m,y_m,z_m\n")
            pose = [[0, 0, 1, 1.0], [0, 1, 0, 2.0], [-1, 0, 0, 3.0], [0, 0, 0, 1]]
            k = {"fx": 10.0, "fy": 10.0, "cx": 4.0, "cy": 3.0}
            (root / "ledger.json").write_text(
                json.dumps(
                    {
                        "depth_size_px": [8, 6],
                        "image_size_px": [80, 60],
                        "frames": [
                            {"frame_id": "000001", "pose": None},
                            {
                                "frame_id": "000002",
                                "pose": {"camera_to_world": pose},
                                "intrinsics_depth_px": k,
                            },
                        ],
                    }
                )
            )
            walk = read_walk_map(root)
            (frame,) = walk.frames
            self.assertEqual(frame.frame_id, "000002")
            self.assertEqual(frame.camera_to_world.tolist(), pose)
            self.assertEqual((frame.camera.width, frame.camera.height), (8, 6))
            self.assertFalse(walk.used_default_intrinsics)

    def test_ordo_sfm_ledger_uses_reference_view_poses(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "cloud.ply").write_text(
                "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                "property float y\nproperty float z\nend_header\n0 0 0\n"
            )
            left = [[1, 0, 0, 1.0], [0, 1, 0, 2.0], [0, 0, 1, 3.0], [0, 0, 0, 1]]
            right = [[1, 0, 0, 9.0], [0, 1, 0, 9.0], [0, 0, 1, 9.0], [0, 0, 0, 1]]
            fisheye = [500.0, 510.0, 640.0, 360.0, -0.05, 0.0, 0.0, 0.0]
            (root / "ledger.json").write_text(
                json.dumps(
                    {
                        "intrinsics": {
                            "left": {"size_px": [1280, 720], "params": fisheye},
                            "right": {"size_px": [1280, 720], "params": fisheye},
                        },
                        "world": "floor-aligned output frame, +Z up, floor z = 0",
                        "summary": {"reference_view": "left"},
                        "frames": [
                            {"frame_id": 0, "views": {"right": {"pose": {}}}},
                            {
                                "frame_id": 10,
                                "views": {
                                    "left": {"pose": {"camera_to_world": left}},
                                    "right": {"pose": {"camera_to_world": right}},
                                },
                            },
                        ],
                    }
                )
            )
            walk = read_walk_map(root)
            (frame,) = walk.frames
            self.assertEqual(frame.camera_to_world.tolist(), left)
            camera = frame.camera
            self.assertEqual(
                (camera.fx, camera.fy, camera.cx, camera.cy),
                (500.0, 510.0, 640.0, 360.0),
            )
            self.assertEqual((camera.width, camera.height), (1280, 720))
            self.assertFalse(walk.used_default_intrinsics)
            self.assertEqual(walk.declared_up, (0.0, 0.0, 1.0))

    def test_ordo_objects_inventory_layout(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            evidence = [
                {"frame_id": 0, "image": "frames/frame-000000.jpg", "score": 0.6},
                {"frame_id": 20, "image": "frames/frame-000020.jpg", "score": 0.7},
            ]
            (root / "inventory.json").write_text(
                json.dumps(
                    {
                        "objects": [
                            {
                                "id": "shelf-section-01",
                                "label": "shelf section",
                                "position_m": [0.0, 5.0, 0.9],
                                "aabb_m": {
                                    "min_m": [-1.0, 4.0, 0.0],
                                    "max_m": [1.0, 6.0, 2.0],
                                },
                                "evidence": evidence,
                            }
                        ]
                    }
                )
            )
            (instance,) = read_inventory(root)
            self.assertEqual(instance.class_name, "shelf section")
            self.assertAlmostEqual(instance.half_extent_m, math.sqrt(12) / 2)
            self.assertEqual(instance.frame_ids, ("000000", "000020"))
            self.assertEqual(
                instance.evidence_paths,
                ("frames/frame-000000.jpg", "frames/frame-000020.jpg"),
            )

    def test_missing_centroid_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "inventory.json").write_text(
                json.dumps([{"id": "a", "class": "door"}])
            )
            with self.assertRaisesRegex(WalkOutputError, "centroid"):
                read_inventory(root)


class StructuralChangeTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        poses = [
            _camera((x, 1.4, z), heading)
            for x in (1.5, 3.0, 4.5)
            for z in (1.3, 3.7)
            for heading in range(0, 360, 45)
        ]
        # Use identical clouds to isolate centroid jitter from registration error.
        self.walk1, self.objects1 = self._write_fixture("walk1", poses)
        self.walk2, self.objects2 = self._write_fixture("walk2", poses)

    def _write_fixture(
        self, name: str, poses: list[NDArray[np.float64]]
    ) -> tuple[Path, Path]:
        return _write_walk(
            self.root,
            name,
            poses=poses,
            boxes={},
            classes={},
            world_from_true=np.eye(4),
            rng=np.random.default_rng(23),
        )

    def _inventories(self, *, matches: int) -> None:
        anchors = [
            ("shelf section", 0.05),
            ("shelf section", 0.10),
            ("shelf", 0.15),
            ("fridge/freezer", 0.20),
            ("fridge", 0.30),
        ][:matches]
        for revisit, directory in enumerate((self.objects1, self.objects2)):
            instances = [
                {
                    "id": f"item-{i}",
                    "label": label,
                    "centroid": [i + revisit * shift, 0.4, 2.0],
                }
                for i, (label, shift) in enumerate(
                    [*anchors, ("basket", 1.0), ("cart", 0.5)]
                )
            ]
            # A structural instance present in just one inventory is not a change.
            instances.append(
                {
                    "id": f"solo-{revisit}",
                    "label": "shelf",
                    "centroid": [0, 0.4, 2.0 + 4 * revisit],
                }
            )
            (directory / "inventory.json").write_text(json.dumps(instances))

    def _detect(self) -> dict[str, object]:
        return detect_changes(
            walk1=self.walk1,
            walk2=self.walk2,
            objects1=self.objects1,
            objects2=self.objects2,
            output=self.root / "out",
            common_frame=True,
        )

    def test_structural_jitter_sets_the_measured_move_threshold(self) -> None:
        self._inventories(matches=5)
        report = self._detect()
        objects = json.loads((self.root / "out" / "change_report.json").read_text())[
            "objects"
        ]
        self.assertEqual(
            {c["class_name"]: (c["status"], c["threshold_cm"]) for c in objects},
            {"basket": ("moved", 78.0), "cart": ("unchanged", 78.0)},
        )
        noise = report["objects_noise"]
        assert isinstance(noise, dict)
        for key, value in {
            "count": 5,
            "median_cm": 15.0,
            "p90_cm": 26.0,
            "threshold_source": "measured",
        }.items():
            self.assertEqual(noise[key], value)

    def test_four_anchors_leave_the_baseline_threshold_in_place(self) -> None:
        self._inventories(matches=4)
        report = self._detect()
        self.assertEqual(report["summary"], {"moved": 2})
        noise = report["objects_noise"]
        assert isinstance(noise, dict)
        self.assertEqual(noise["count"], 4)
        self.assertEqual(noise["threshold_source"], "baseline")
        self.assertEqual(noise["move_threshold_cm"], 15.0)
        self.assertEqual(
            noise["reason"],
            "fewer than 5 structural matches; baseline threshold retained",
        )

    def test_custom_anchor_labels_replace_the_defaults(self) -> None:
        self._inventories(matches=5)
        report = detect_changes(
            walk1=self.walk1,
            walk2=self.walk2,
            objects1=self.objects1,
            objects2=self.objects2,
            output=self.root / "out",
            common_frame=True,
            structural_classes=frozenset({" CART "}),
        )
        objects = json.loads((self.root / "out" / "change_report.json").read_text())[
            "objects"
        ]
        classes = {c["class_name"] for c in objects}
        self.assertIn("fridge", classes)
        self.assertNotIn("cart", classes)
        noise = report["objects_noise"]
        assert isinstance(noise, dict)
        self.assertEqual(noise["count"], 1)
        self.assertEqual(noise["p90_cm"], 50.0)


class ScaleUnknownGuardTest(unittest.TestCase):
    def test_scale_unknown_requires_common_frame(self) -> None:
        # Walk 1's nominal scale would be applied to a walk from another SfM
        # model; reject before any input is read.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with self.assertRaisesRegex(ChangeInputError, "--common-frame"):
                detect_changes(
                    walk1=root / "absent1",
                    objects1=None,
                    walk2=root / "absent2",
                    objects2=None,
                    output=root / "out",
                    scale_unknown=True,
                )
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()


class JointSfmFrameTest(unittest.TestCase):
    """Walks already share one frame in unknown units, with a passer-by.

    Map units are metres x 2.5 (as from SfM). Cameras sit 1.4 m above the
    floor, matching the nominal-height prior by construction, so this checks
    the plumbing of nominal scale and map-unit reporting, not the prior.
    """

    report: Any  # decoded JSON report under test

    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rng = np.random.default_rng(11)
            classes = {n: c for n, (c, _) in STATIC.items()}
            classes |= {"box-1": "box", "person-1": "person"}
            static = {n: box for n, (_, box) in STATIC.items()}
            poses = [
                _camera((x, 1.4, z), heading)
                for x in (1.5, 3.0, 4.5)
                for z in (1.3, 3.7)
                for heading in range(0, 360, 45)
            ]
            person: Box = ((5.0, 0.0, 1.0), (5.4, 1.75, 1.3))
            common = {"world_from_true": np.eye(4), "units_per_metre": 2.5}
            walk1 = _write_walk(
                root,
                "walk1",
                poses=poses,
                boxes=static | {"box-1": BOX_WALK1},
                classes=classes,
                rng=rng,
                **common,  # pyright: ignore[reportArgumentType]
            )
            walk2 = _write_walk(
                root,
                "walk2",
                poses=poses[1:],
                boxes=static | {"box-1": BOX_WALK2, "person-1": person},
                classes=classes,
                rng=rng,
                **common,  # pyright: ignore[reportArgumentType]
            )
            cls.report, _ = _run_change(
                walk1, walk2, root / "out", "--common-frame", "--scale-unknown"
            )

    def test_common_frame_stays_identity_and_validates(self) -> None:
        registration = self.report["registration"]
        recovered = np.array(registration["transform_walk2_to_walk1_map_units"])
        # Common frame: identity is kept exactly; ICP only reports a diagnostic.
        self.assertEqual(recovered.tolist(), np.eye(4).tolist())
        self.assertIsNotNone(registration["rejected_icp_update_cm"])
        self.assertEqual(registration["status"], "pass")
        # Overlap fitness is reported but does not gate a shared frame.
        self.assertIn("not gated", registration["gates"]["fitness"])
        self.assertTrue(math.isfinite(registration["uncertainty_map_units"]))
        for fold in registration["held_out"]["folds"]:
            self.assertGreater(fold["held_out_points"], 100)

    def test_units_are_labelled_nominal(self) -> None:
        units = self.report["units"]
        self.assertEqual(units["map_units"], "SfM units (scale unknown)")
        self.assertIn("NOMINAL", units["basis"])
        self.assertAlmostEqual(units["nominal_metres_per_map_unit"], 0.4, delta=0.03)

    def test_moved_box_found_in_nominal_metres(self) -> None:
        change = _find(self.report, "box-1")
        self.assertEqual(change["status"], "moved")
        self.assertAlmostEqual(change["displacement_cm"], 80.0, delta=8.0)

    def test_person_is_transient_not_added(self) -> None:
        statuses = [
            c["walk2"]["instance_id"] for c in self.report["objects"] if c["walk2"]
        ]
        self.assertNotIn("person-1", statuses)
        excluded = self.report["transients"]["person_instances_excluded"]
        self.assertEqual([e["instance_id"] for e in excluded], ["person-1"])
        centre = np.add(np.array([5.0, 0.0, 1.0]), np.array([5.4, 1.75, 1.3])) / 2
        clusters = self.report["geometry_changes"]["clusters"]
        near = [
            c
            for c in clusters
            if np.linalg.norm(np.array(c["centroid_m"]) - centre) < 0.6
        ]
        self.assertTrue(near, clusters)
        for cluster in near:
            self.assertEqual(cluster["transient"], "near a detected person")


class PerFrameDepthVisibilityTest(unittest.TestCase):
    """A spot occupied early and seen through later ends ``free`` (a passer-by)."""

    def test_final_state_follows_the_last_depth_frame(self) -> None:
        camera = PinholeCamera(fx=32.0, fy=32.0, cx=32.0, cy=24.0, width=64, height=48)
        frames = tuple(
            CameraFrame(frame_id=f"{i:06d}", camera_to_world=np.eye(4), camera=camera)
            for i in range(4)
        )
        # Frames 0-1: a surface at 2 m (person); frames 2-3: wall at 4 m.
        rasters = {
            f"{i:06d}": np.full((48, 64), 2.0 if i < 2 else 4.0) for i in range(4)
        }
        model = VisibilityModel(
            frames, np.zeros((0, 3)), max_range_m=5.0, depth_of=rasters.get
        )
        points = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, -1.0]])
        states = model.final_state(points, tolerance_m=0.1).tolist()
        self.assertEqual(states, [0, 1, -1])
