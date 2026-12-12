import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from PIL import Image

from dataset.scene import load_scene
from ordo.inventory import InventorySettings, build_walk_inventory
from ordo.objects import Detection, DetectorInfo, WithPersonDetector
from ordo.walk_source import (
    Camera,
    WalkError,
    WalkFrame,
    localize_from_points,
    read_walk,
    visible_points,
)

FISHEYE = Camera(
    model="OPENCV_FISHEYE",
    width=64,
    height=48,
    params=(20.0, 20.0, 32.0, 24.0, 0.0, 0.0, 0.0, 0.0),
)


def box_detection(
    label: str, box: tuple[float, float, float, float], score: float = 0.9
) -> Detection:
    mask = np.zeros((48, 64), dtype=bool)
    left, top, right, bottom = (int(v) for v in box)
    mask[top:bottom, left:right] = True
    return Detection(label=label, score=score, box_px=box, mask=mask)


def identity_frame(x: float = 0.0) -> WalkFrame:
    pose = np.eye(4)
    pose[0, 3] = x
    pose.setflags(write=False)
    return WalkFrame(
        frame_id=0,
        timestamp_s=0.0,
        image=Path("unused"),
        camera=FISHEYE,
        camera_to_world=pose,
    )


def scene_cloud() -> NDArray[np.float64]:
    """A 1x1 square at z=2 centred on the axis, in front of a wall at z=5."""
    g = np.linspace(-0.5, 0.5, 21)
    obj = np.array([(x, y, 2.0) for x in g for y in g])
    w = np.arange(-3.0, 3.01, 0.1)
    wall = np.array([(x, y, 5.0) for x in w for y in w])
    cloud = np.vstack([obj, wall])
    cloud.setflags(write=False)
    return cloud


class FisheyeProjectionTests(TestCase):
    def test_opencv_fisheye_matches_closed_form(self) -> None:
        theta, k1 = 0.5, 0.1
        camera = Camera(
            model="OPENCV_FISHEYE",
            width=64,
            height=48,
            params=(20.0, 22.0, 32.0, 24.0, k1, 0.0, 0.0, 0.0),
        )
        points = np.array(
            [[math.tan(theta), 0.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]]
        )
        uv, front = camera.project(points)
        expected_u = 32.0 + 20.0 * theta * (1 + k1 * theta**2)
        assert_allclose(uv[0], [expected_u, 24.0], atol=1e-9)
        assert_allclose(uv[1], [32.0, 24.0], atol=1e-9)
        self.assertEqual(front.tolist(), [True, True, False])
        self.assertTrue(np.isnan(uv[2]).all())

    def test_fisheye_differs_from_pinhole_off_axis(self) -> None:
        # At 60 degrees off axis a pinhole would put the point at f*tan(60°) = 34.6 px.
        uv, _ = FISHEYE.project(np.array([[math.tan(math.radians(60)), 0.0, 1.0]]))
        self.assertAlmostEqual(
            float(uv[0, 0]) - 32.0, 20.0 * math.radians(60), places=9
        )

    def test_zbuffer_keeps_nearest_point_per_cell(self) -> None:
        cloud = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])
        points = visible_points(identity_frame(), cloud)
        self.assertEqual(points.depth.tolist(), [2.0])

    def test_localizes_object_not_wall_behind_it(self) -> None:
        points = visible_points(identity_frame(), scene_cloud())
        located = localize_from_points(
            box_detection("cup", (27, 19, 37, 29)), points, min_points=20
        )
        assert located is not None
        assert_allclose(located.centroid_m, (0.0, 0.0, 2.0), atol=0.05)
        self.assertAlmostEqual(located.median_depth_m, 2.0)
        # Right of the square (|u - 32| > 4.9 px) but inside the wall (< 10.8 px).
        wall_only = localize_from_points(
            box_detection("cup", (38, 20, 42, 28)), points, min_points=1
        )
        assert wall_only is not None
        self.assertAlmostEqual(wall_only.median_depth_m, 5.0)


class Scripted:
    def __init__(self, per_call: list[list[Detection]], name: str = "scripted") -> None:
        self.per_call = per_call
        self.calls = 0
        self.name = name

    def describe(self) -> DetectorInfo:
        return DetectorInfo(
            name=self.name,
            version="test",
            weights=self.name,
            weights_sha256="0" * 64,
            settings={},
        )

    def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
        result = self.per_call[self.calls] if self.calls < len(self.per_call) else []
        self.calls += 1
        return result


class WalkInventoryTests(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.walk_dir = root / "run" / "mono"
        self.images = root / "run" / "work" / "images"
        (self.images / "mono").mkdir(parents=True)
        self.walk_dir.mkdir(parents=True)
        frames: list[object] = []
        for i, x in enumerate((0.0, 0.03, -0.03)):
            frame_id = i * 10
            name = f"mono/f{frame_id:06d}.jpg"
            image = np.full((48, 64, 3), 100, dtype=np.uint8)
            image[0:16, 48:64] = ((np.indices((16, 16)).sum(axis=0) % 2) * 255)[
                ..., None
            ]
            Image.fromarray(image).save(self.images / name, quality=95)
            pose = np.eye(4)
            pose[0, 3] = x
            frames.append(
                {
                    "frame_id": frame_id,
                    "timestamp_s": i / 3,
                    "views": {
                        "mono": {
                            "image": name,
                            "pose": {"camera_to_world": pose.tolist()},
                        }
                    },
                }
            )
        frames.append(
            {
                "frame_id": 30,
                "timestamp_s": 1.0,
                "views": {"mono": {"image": "mono/f000030.jpg", "pose": None}},
            }
        )
        ledger = {
            "world": "floor-aligned output frame, +Z up, floor z = 0, units sfm",
            "intrinsics": {
                "mono": {
                    "model": "OPENCV_FISHEYE",
                    "size_px": [64, 48],
                    "params": [20.0, 20.0, 32.0, 24.0, 0.0, 0.0, 0.0, 0.0],
                }
            },
            "summary": {"reference_view": "mono"},
            "frames": frames,
        }
        (self.walk_dir / "ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
        cloud = scene_cloud().astype("<f4")
        header = (
            "ply\nformat binary_little_endian 1.0\ncomment sfm units\n"
            f"element vertex {len(cloud)}\nproperty float x\nproperty float y\n"
            "property float z\nend_header\n"
        )
        (self.walk_dir / "cloud.ply").write_bytes(
            header.encode("ascii") + cloud.tobytes()
        )

    def test_reads_ledger_cloud_and_skips_unregistered(self) -> None:
        walk = read_walk(self.walk_dir, images_root=self.images)
        self.assertEqual([f.frame_id for f in walk.frames], [0, 10, 20])
        self.assertEqual(
            (walk.unregistered, walk.metric, walk.world_up), (1, False, (0.0, 0.0, 1.0))
        )
        self.assertEqual(len(walk.cloud_xyz), 21 * 21 + 61 * 61)

    def test_rejects_unsupported_camera(self) -> None:
        ledger = json.loads((self.walk_dir / "ledger.json").read_text())
        ledger["intrinsics"]["mono"]["model"] = "FOV"
        (self.walk_dir / "ledger.json").write_text(json.dumps(ledger))
        with self.assertRaisesRegex(WalkError, "unsupported camera model FOV"):
            read_walk(self.walk_dir, images_root=self.images)

    def test_inventory_in_sfm_units_with_blurred_people(self) -> None:
        walk = read_walk(self.walk_dir, images_root=self.images)
        cup = box_detection("cup", (27, 19, 37, 29))
        primary = Scripted(
            [[cup], [cup], [cup, box_detection("person", (48, 0, 64, 16), 0.05)]]
        )
        people = Scripted(
            [[], [], [box_detection("person", (48, 0, 64, 16), 0.5)]], name="people"
        )
        output = self.walk_dir.parent / "objects"
        result = build_walk_inventory(
            walk,
            output=output,
            detector=WithPersonDetector(primary, people),
            settings=InventorySettings(stride=1, min_views=2),
        )
        self.assertEqual((result.supported, result.per_class), (1, {"cup": 1}))
        scene = load_scene(output / "inventory.json")
        self.assertEqual(scene.up_axis, "z")
        [obj] = scene.objects
        assert_allclose(obj.position_m, (0.0, 0.0, 2.0), atol=0.05)
        self.assertEqual([e.frame_id for e in obj.evidence], [0, 10, 20])
        manifest = cast(
            dict[str, object], json.loads((output / "inventory.json").read_text())
        )
        self.assertEqual(manifest["units"], "SfM units (scale unknown)")
        thresholds = cast(dict[str, dict[str, object]], manifest["inventory"])[
            "thresholds"
        ]
        self.assertAlmostEqual(
            cast(float, thresholds["merge_distance"]), 0.24, places=3
        )
        # Cameras sit at floor height here, so the gap falls back to 0.5 x merge.
        self.assertAlmostEqual(
            cast(float, thresholds["shelving_max_gap"]), 0.12, places=3
        )
        report = json.loads((output / "report.json").read_text())
        # The primary's low-score person is ignored; the person model's one is blurred.
        self.assertEqual(report["frames"]["with_people_blurred"], 1)
        with Image.open(output / "frames" / "frame-000020.jpg") as im:
            blurred = np.asarray(im.convert("L"), dtype=np.float64)[2:14, 50:62]
        with Image.open(output / "frames" / "frame-000000.jpg") as im:
            sharp = np.asarray(im.convert("L"), dtype=np.float64)[2:14, 50:62]
        self.assertLess(blurred.std(), sharp.std() / 4)

    def test_walk_mode_merges_co_visible_shelf_sections_at_camera_height_scale(
        self,
    ) -> None:
        ledger = json.loads((self.walk_dir / "ledger.json").read_text())
        for frame in ledger["frames"]:
            pose = frame["views"]["mono"]["pose"]
            if pose is not None:
                pose["camera_to_world"][2][3] = 0.7
        (self.walk_dir / "ledger.json").write_text(json.dumps(ledger))
        walk = read_walk(self.walk_dir, images_root=self.images)
        # Two overlapping sections of the square at z=2 (depth 1.3), seen together
        # in every frame: association keeps them apart, the run merge joins them.
        left = box_detection("shelf section", (26, 18, 35, 30), 0.8)
        right = box_detection("shelf section", (29, 18, 38, 30), 0.7)
        output = self.walk_dir.parent / "objects"
        result = build_walk_inventory(
            walk,
            output=output,
            detector=Scripted([[left, right]] * 3),
            settings=InventorySettings(stride=1, min_views=2),
        )
        self.assertEqual(result.per_class, {"shelf section": 1})
        [obj] = load_scene(output / "inventory.json").objects
        self.assertEqual(obj.views, 3)
        self.assertEqual([e.frame_id for e in obj.evidence], [0, 0, 10, 10, 20, 20])
        manifest = cast(
            dict[str, dict[str, dict[str, object]]],
            json.loads((output / "inventory.json").read_text()),
        )
        # 0.25 m at a nominal 1.4 m median camera height of 0.7 SfM units.
        self.assertAlmostEqual(
            cast(float, manifest["inventory"]["thresholds"]["shelving_max_gap"]),
            0.125,
        )
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(
            report["duplicate_audit"]["class_histogram"], {"shelf section": 1}
        )
