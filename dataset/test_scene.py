import json
import struct
import tempfile
import unittest
from pathlib import Path

from dataset.scene import SceneValidationError, load_scene

SFM_UNITS = "SfM units (scale unknown)"


class SceneLoaderTests(unittest.TestCase):
    def test_example_is_loadable(self) -> None:
        root = Path(__file__).parent
        scene = load_scene(root / "example/scene.json")
        self.assertEqual((scene.version, scene.up_axis, len(scene.path_m)), (1, "y", 2))

    def test_sfm_path_requires_explicit_scale_unknown_units(self) -> None:
        manifest: dict[str, object] = {
            "version": 1,
            "title": "synthetic",
            "up_axis": "z",
            "path_sfm": [[1, 2, 3]],
        }
        self.assert_rejected_manifest(manifest, "units")
        self.assert_rejected_manifest({**manifest, "units": "metres"}, "units")
        self.assert_rejected_manifest(
            {**manifest, "units": SFM_UNITS, "path_m": []}, "path"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(
                json.dumps({**manifest, "units": SFM_UNITS}), encoding="utf-8"
            )
            scene = load_scene(path)
            self.assertEqual((scene.units, scene.path), (SFM_UNITS, ((1.0, 2.0, 3.0),)))

    def test_sfm_inventory_geometry_inherits_declared_units_despite_legacy_keys(
        self,
    ) -> None:
        inventory: dict[str, object] = {
            "version": 1,
            "title": "synthetic inventory",
            "up_axis": "z",
            "length_units": "sfm",
            "path_m": [[2, 3, 4]],
            "objects": [
                {
                    "id": "bin-01",
                    "label": "bin",
                    "position_m": [3, 4, 5],
                    "aabb_m": {"min_m": [2, 3, 4], "max_m": [4, 5, 6]},
                    "evidence": [],
                }
            ],
        }
        self.assert_rejected_manifest(inventory, "units")
        self.assert_rejected_manifest({**inventory, "units": "m"}, "units")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inventory.json"
            path.write_text(
                json.dumps({**inventory, "units": SFM_UNITS}), encoding="utf-8"
            )
            scene = load_scene(path)
            self.assertEqual((scene.units, scene.path), (SFM_UNITS, ((2, 3, 4),)))
            [obj] = scene.objects
            self.assertEqual(obj.position, (3, 4, 5))
            self.assertEqual(obj.aabb, ((2, 3, 4), (4, 5, 6)))

    def test_all_viewer_manifest_fields_and_optional_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "redacted").mkdir()
            path = Path(directory) / "scene.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "title": "fixture",
                        "up_axis": "z",
                        "path_m": [[1, 2, 3]],
                        "objects": [
                            {
                                "id": "id",
                                "label": "label",
                                "position_m": [4, 5, 6],
                                "evidence": [
                                    {
                                        "frame_id": 7,
                                        "caption": "note",
                                        "image": "redacted/frame.jpg",
                                    }
                                ],
                            }
                        ],
                        "extra_viewer_metadata": {"source": "synthetic"},
                    }
                ),
                encoding="utf-8",
            )
            scene = load_scene(path)
            self.assertEqual(scene.path_m, ((1.0, 2.0, 3.0),))
            self.assertEqual(scene.objects[0].position_m, (4.0, 5.0, 6.0))
            self.assertEqual(scene.objects[0].evidence[0].image, "redacted/frame.jpg")

    def test_relative_image_path_cannot_escape(self) -> None:
        self.assert_rejected_image_path("../private.jpg", "escapes")
        self.assert_rejected_image_path("nested/../../private.jpg", "escapes")
        self.assert_rejected_image_path(r"..\private.jpg", "local relative path")
        self.assert_rejected_image_path(r"C:\private.jpg", "local relative path")
        self.assert_rejected_image_path("https://example.invalid/frame.jpg", "URL")
        self.assert_rejected_image_path("//example.invalid/frame.jpg", "URL")

    def test_explicit_null_optional_evidence_is_rejected(self) -> None:
        self.assert_rejected_evidence_field("caption", None, "caption")
        self.assert_rejected_evidence_field("image", None, "image")

    def test_boolean_version_is_rejected(self) -> None:
        self.assert_rejected_manifest(
            {"version": True, "title": "test", "up_axis": "y"}, "version"
        )

    def test_frame_id_uses_exact_safe_json_integer_domain(self) -> None:
        for token in (
            "9007199254740993.0",
            "7.0000000000000001",
            "7.5",
            "-1",
            "9007199254740992",
        ):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "scene.json"
                path.write_text(
                    '{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":'
                    + token
                    + "}]}]}",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(SceneValidationError, "frame_id"):
                    load_scene(path)
        for token in ("7.0", "1e0"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "scene.json"
                path.write_text(
                    '{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":'
                    + token
                    + "}]}]}",
                    encoding="utf-8",
                )
                self.assertEqual(
                    load_scene(path).objects[0].evidence[0].frame_id,
                    int(token.split(".")[0]) if token == "7.0" else 1,
                )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(
                '{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":9007199254740991}]}]}',
                encoding="utf-8",
            )
            self.assertEqual(
                load_scene(path).objects[0].evidence[0].frame_id, 9007199254740991
            )

    def test_huge_numeric_coordinate_has_indexed_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(
                '{"version":1,"title":"x","up_axis":"z","path_m":[[1e10000,0,0]]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                SceneValidationError, r"path_m\[0\]\[0\].*(finite|range)"
            ):
                load_scene(path)

    def test_malformed_url_has_actionable_image_field(self) -> None:
        self.assert_rejected_image_path("//[invalid", "evidence\\[0\\].image")

    def test_cyclic_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cycle.jpg").symlink_to("cycle.jpg")
            manifest = root / "scene.json"
            manifest.write_text(
                '{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":1,"image":"cycle.jpg"}]}]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SceneValidationError, "evidence\\[0\\].image"):
                load_scene(manifest)

    def test_symlink_image_path_cannot_escape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            root.mkdir()
            outside = Path(directory) / "secret.jpg"
            outside.touch()
            (root / "leak.jpg").symlink_to(outside)
            manifest = root / "scene.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "title": "test",
                        "up_axis": "z",
                        "objects": [
                            {
                                "id": "x",
                                "label": "x",
                                "position_m": [0, 0, 0],
                                "evidence": [{"frame_id": 1, "image": "leak.jpg"}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SceneValidationError, "escapes"):
                load_scene(manifest)

    def assert_rejected_image_path(self, image: str, message: str) -> None:
        self.assert_rejected_evidence_field("image", image, message)

    def assert_rejected_evidence_field(
        self, field: str, value: object, message: str
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            manifest = {
                "version": 1,
                "title": "test",
                "up_axis": "z",
                "objects": [
                    {
                        "id": "x",
                        "label": "x",
                        "position_m": [0, 0, 0],
                        "evidence": [{"frame_id": 1, field: value}],
                    }
                ],
            }
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, message):
                load_scene(path)

    def test_inventory_fields_are_typed_and_validated(self) -> None:
        def manifest(
            obj: dict[str, object], ev: dict[str, object]
        ) -> dict[str, object]:
            base_ev: dict[str, object] = {"frame_id": 5, **ev}
            return {
                "version": 1,
                "title": "x",
                "up_axis": "y",
                "objects": [
                    {
                        "id": "cup-01",
                        "label": "cup",
                        "position_m": [0, 0, 0],
                        "evidence": [base_ev],
                        **obj,
                    }
                ],
            }

        good = manifest(
            {
                "aabb_m": {"min_m": [0, 0, 0], "max_m": [1, 1, 1]},
                "views": 2,
                "confidence": 0.5,
                "support": "supported",
            },
            {
                "timestamp_s": 1.5,
                "bbox_px": [1, 2, 3, 4],
                "sha256": "a" * 64,
                "review": "pending_human_review",
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(good), encoding="utf-8")
            obj = load_scene(path).objects[0]
            self.assertEqual(
                (obj.aabb_m, obj.views, obj.confidence, obj.support),
                (((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 2, 0.5, "supported"),
            )
            self.assertEqual(
                (
                    obj.evidence[0].bbox_px,
                    obj.evidence[0].sha256,
                    obj.evidence[0].review,
                ),
                ((1.0, 2.0, 3.0, 4.0), "a" * 64, "pending_human_review"),
            )
        self.assert_rejected_manifest(
            manifest({"aabb_m": {"min_m": [2, 0, 0], "max_m": [1, 1, 1]}}, {}), "aabb_m"
        )
        self.assert_rejected_manifest(manifest({"views": 0}, {}), "views")
        self.assert_rejected_manifest(manifest({"confidence": 1.5}, {}), "confidence")
        self.assert_rejected_manifest(manifest({}, {"sha256": "ABC"}), "sha256")
        self.assert_rejected_manifest(
            manifest({}, {"bbox_px": [3, 0, 1, 1]}), "bbox_px"
        )
        self.assert_rejected_manifest(
            manifest({}, {"review": "approved-by-detector"}), "review"
        )

    def assert_rejected_manifest(
        self, manifest: dict[str, object], message: str
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, message):
                load_scene(path)

    def test_json_nonfinite_constants_rejected_by_cli(self) -> None:
        import subprocess
        import sys

        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "scene.json"
                path.write_text(
                    '{"version":1,"title":"x","up_axis":"z","path_m":[['
                    + token
                    + ",0,0]]}",
                    encoding="utf-8",
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).parent / "verify.py"),
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)

    def test_symlink_cycle_before_missing_leaf_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a").symlink_to("b")
            (root / "b").symlink_to("a")
            manifest = root / "scene.json"
            manifest.write_text(
                '{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":1,"image":"a/missing.jpg"}]}]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SceneValidationError, "image"):
                load_scene(manifest)

    def test_nonfinite_coordinates_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(
                '{"version":1,"title":"x","up_axis":"z","path_m":[[NaN,0,0]]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                SceneValidationError, "invalid JSON numeric constant"
            ):
                load_scene(path)


class SfmVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "mini"
        self.root.mkdir()
        self.write_json(
            "scene.json",
            {
                "version": 1,
                "title": "miniature",
                "up_axis": "z",
                "units": SFM_UNITS,
                "path_sfm": [[1, 2, 3]],
            },
        )
        self.pose = [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
        self.ledger: dict[str, object] = {
            # Exact `ordo sfm` declaration (ordo/walk_run.py) for a scale-unknown walk.
            "world": "floor-aligned output frame, +Z up, floor z = 0, units sfm",
            "summary": {"reference_view": "left"},
            "intrinsics": {
                "left": {
                    "model": "OPENCV_FISHEYE",
                    "size_px": [100, 80],
                    "params": [60, 61, 50, 40, 0.1, 0, 0, 0],
                },
                "right": {
                    "model": "OPENCV_FISHEYE",
                    "size_px": [100, 80],
                    "params": [65, 64, 50, 40, 0, 0, 0, 0],
                },
            },
            "frames": [
                {
                    "frame_id": 7,
                    "timestamp_s": 0.25,
                    "views": {
                        "left": {"pose": {"camera_to_world": self.pose}},
                        "right": {"pose": None, "pose_missing_reason": "unregistered"},
                    },
                }
            ],
        }
        self.write_json("ledger.json", self.ledger)
        self.trajectory_header = (
            "walk,frame_id,timestamp_s,x_sfm,y_sfm,z_sfm,height_above_plan_floor_sfm\n"
        )
        (self.root / "trajectory.csv").write_text(
            self.trajectory_header + "mini,7,0.250000,1,2,3,3\n", encoding="utf-8"
        )
        self.cloud_header = (
            b"ply\nformat binary_little_endian 1.0\ncomment ordo sfm mini; units sfm\n"
            b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
            b"property uchar red\nproperty uchar green\nproperty uchar blue\nproperty ushort view_support\nend_header\n"
        )
        (self.root / "cloud.ply").write_bytes(
            self.cloud_header + struct.pack("<fffBBBH", -2, 8, 0.5, 9, 10, 11, 1)
        )

    def write_json(self, name: str, value: object) -> None:
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def test_walk_loads_with_original_units_and_geometry(self) -> None:
        from dataset.verify import verify_dataset

        result = verify_dataset(self.root)
        self.assertEqual(
            (result.scene.units, result.scene.up_axis, result.scene.path),
            (SFM_UNITS, "z", ((1, 2, 3),)),
        )
        walk = result.walk
        assert walk is not None
        [ledger] = walk.ledgers
        left, right = ledger.cameras
        self.assertEqual(
            (left.view, right.view, left.size_px, left.params[4], right.params[0]),
            ("left", "right", (100, 80), 0.1, 65),
        )
        [frame] = ledger.frames
        self.assertEqual(
            frame.views[0].camera_to_world, tuple(tuple(row) for row in self.pose)
        )
        self.assertIsNone(frame.views[1].camera_to_world)
        [row] = walk.trajectory
        self.assertEqual(
            (row.walk, row.frame_id, row.timestamp_s, row.position),
            ("mini", 7, 0.25, (1, 2, 3)),
        )
        self.assertEqual(tuple(walk.cloud.points()), ((-2, 8, 0.5),))

    def test_invalid_fisheye_intrinsics_are_rejected(self) -> None:
        from dataset.verify import verify_dataset

        self.write_json(
            "ledger.json",
            {
                **self.ledger,
                "intrinsics": {
                    "left": {
                        "model": "OPENCV_FISHEYE",
                        "size_px": [100, 80],
                        "params": [10, 10, 8, 8],
                    }
                },
            },
        )
        with self.assertRaisesRegex(
            SceneValidationError, r"ledger\.json.*intrinsics\.left\.params"
        ):
            verify_dataset(self.root)

    def test_invalid_camera_rotation_is_rejected_even_with_matching_position(
        self,
    ) -> None:
        from dataset.verify import verify_dataset

        self.pose[0][0] = 0
        self.write_json("ledger.json", self.ledger)
        with self.assertRaisesRegex(
            SceneValidationError, r"ledger\.json.*camera_to_world.*rotation"
        ):
            verify_dataset(self.root)

    def test_non_numeric_and_inconsistent_trajectory_are_rejected(self) -> None:
        from dataset.verify import verify_dataset

        for x, message in [
            ("not-a-number", "invalid numeric"),
            ("nan", "non-finite"),
            ("9", "does not match"),
        ]:
            with self.subTest(x=x):
                (self.root / "trajectory.csv").write_text(
                    self.trajectory_header + f"mini,7,0.250000,{x},2,3,3\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    SceneValidationError, rf"trajectory\.csv.*{message}"
                ):
                    verify_dataset(self.root)

    def test_non_ply_truncated_and_nonfinite_clouds_are_rejected(self) -> None:
        from dataset.verify import verify_dataset

        for payload, message in [
            (b"not PLY", "header"),
            (self.cloud_header, "truncated"),
            (
                self.cloud_header
                + struct.pack("<fffBBBH", 1, float("nan"), 2, 9, 10, 11, 1),
                "non-finite",
            ),
        ]:
            with self.subTest(message=message):
                (self.root / "cloud.ply").write_bytes(payload)
                with self.assertRaisesRegex(
                    SceneValidationError, rf"cloud\.ply.*{message}"
                ):
                    verify_dataset(self.root)

    def test_joint_export_verifies_sibling_ledger_not_just_summary(self) -> None:
        from dataset.verify import verify_dataset

        joint = self.root.parent / "joint"
        joint.mkdir()
        for name in ("scene.json", "trajectory.csv", "cloud.ply"):
            (joint / name).write_bytes((self.root / name).read_bytes())
        transform = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        (joint / "ledger.json").write_text(
            json.dumps({"walks": ["mini"], "out_from_sfm": transform}), encoding="utf-8"
        )
        result = verify_dataset(joint / "scene.json")
        assert result.walk is not None
        self.assertEqual([ledger.walk for ledger in result.walk.ledgers], ["mini"])
        self.write_json("ledger.json", {**self.ledger, "frames": [None]})
        with self.assertRaisesRegex(
            SceneValidationError, r"mini/ledger\.json.*frames\[0\]"
        ):
            verify_dataset(joint)

    def test_fisheye_params_and_poses_have_fixed_shapes(self) -> None:
        from dataset.verify import verify_dataset

        walk = verify_dataset(self.root).walk
        assert walk is not None
        [ledger] = walk.ledgers
        self.assertEqual(
            ledger.cameras[0].params, (60.0, 61.0, 50.0, 40.0, 0.1, 0.0, 0.0, 0.0)
        )
        matrix = ledger.frames[0].views[0].camera_to_world
        assert matrix is not None
        self.assertEqual([len(row) for row in matrix], [4, 4, 4, 4])

    def test_ledger_world_declaring_other_units_is_rejected(self) -> None:
        from dataset.verify import verify_dataset

        frame = "floor-aligned output frame, +Z up, floor z = 0"
        for world, message in [
            (f"{frame}, units m", r"declares units \['m'\]"),
            (f"{frame}, units sfm (metres)", r"declares units \['m', 'sfm'\]"),
            (f"{frame}, metres", r"declares units \['m'\]"),
            (frame, r"declares units \[\]"),
            ("camera frame, +Y down, units sfm", "is not the frame"),
            (None, "must be a string"),
        ]:
            with self.subTest(world=world):
                self.write_json("ledger.json", {**self.ledger, "world": world})
                with self.assertRaisesRegex(
                    SceneValidationError, rf"ledger\.json: world.*{message}"
                ):
                    verify_dataset(self.root)
        ledger = dict(self.ledger)
        del ledger["world"]
        self.write_json("ledger.json", ledger)
        with self.assertRaisesRegex(SceneValidationError, r"ledger\.json: world"):
            verify_dataset(self.root)

    def test_joint_ledger_world_declaring_metres_is_rejected(self) -> None:
        from dataset.verify import verify_dataset

        joint = self.root.parent / "joint"
        joint.mkdir()
        for name in ("scene.json", "trajectory.csv", "cloud.ply"):
            (joint / name).write_bytes((self.root / name).read_bytes())
        transform = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        (joint / "ledger.json").write_text(
            json.dumps(
                {
                    "walks": ["mini"],
                    "out_from_sfm": transform,
                    "world": "floor-aligned output frame, +Z up, floor z = 0, units m",
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            SceneValidationError, r"joint/ledger\.json: world.*\['m'\]"
        ):
            verify_dataset(joint)

    def test_cloud_comment_declaring_other_units_is_rejected(self) -> None:
        from dataset.verify import verify_dataset

        payload = struct.pack("<fffBBBH", -2, 8, 0.5, 9, 10, 11, 1)
        for comment, message in [
            (b"ordo sfm mini; units m", r"\['m'\]"),
            (b"ordo sfm mini; units sfm\ncomment scale: metres", r"\['m', 'sfm'\]"),
            (b"ordo sfm mini", r"\[\]"),
        ]:
            with self.subTest(comment=comment):
                header = self.cloud_header.replace(b"ordo sfm mini; units sfm", comment)
                (self.root / "cloud.ply").write_bytes(header + payload)
                with self.assertRaisesRegex(
                    SceneValidationError,
                    rf"cloud\.ply: header comments declare units {message}",
                ):
                    verify_dataset(self.root)

    def test_metric_trajectory_columns_are_rejected(self) -> None:
        from dataset.verify import verify_dataset

        (self.root / "trajectory.csv").write_text(
            "walk,frame_id,timestamp_s,x_m,y_m,z_m,height_above_plan_floor_m\n"
            "mini,7,0.250000,1,2,3,3\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            SceneValidationError, r"trajectory\.csv: coordinate columns.*\['m'\]"
        ):
            verify_dataset(self.root)

    def test_walk_scene_must_use_path_sfm(self) -> None:
        from dataset.verify import verify_dataset

        scene: dict[str, object] = {
            "version": 1,
            "title": "miniature",
            "up_axis": "z",
            "units": SFM_UNITS,
            "path_m": [[1, 2, 3]],
        }
        self.write_json("scene.json", scene)
        with self.assertRaisesRegex(SceneValidationError, "path_m.*use path_sfm"):
            verify_dataset(self.root)
        # Even the inventory-only legacy spelling is not a walk scene.
        self.write_json("scene.json", {**scene, "length_units": "sfm"})
        with self.assertRaisesRegex(
            SceneValidationError, "walk scene must store its path as path_sfm"
        ):
            verify_dataset(self.root)

    def test_scene_declarations_contradicting_sfm_units_are_rejected(self) -> None:
        from dataset.verify import verify_dataset

        scene: dict[str, object] = {
            "version": 1,
            "up_axis": "z",
            "units": SFM_UNITS,
            "path_sfm": [[1, 2, 3]],
        }
        for extra, message in [
            ({"title": "mini · floor-aligned, +Z up, units m"}, r"title.*\['m'\]"),
            ({"title": "mini", "length_units": "m"}, "length_units 'm' contradicts"),
        ]:
            with self.subTest(extra=extra):
                self.write_json("scene.json", {**scene, **extra})
                with self.assertRaisesRegex(SceneValidationError, message):
                    verify_dataset(self.root)

    def test_sfm_inventory_with_legacy_path_m_verifies(self) -> None:
        from dataset.verify import verify_dataset

        inventory: dict[str, object] = {
            "version": 1,
            "title": "Object inventory: walk mini (left), units SfM units (scale unknown)",
            "up_axis": "z",
            "units": SFM_UNITS,
            "length_units": "sfm",
            "capture": {
                "coordinate_frame": "floor-aligned output frame, +Z up, floor z = 0, units sfm"
            },
            "path_m": [[1, 2, 3]],
            "objects": [],
        }
        path = self.root.parent / "inventory.json"
        path.write_text(json.dumps(inventory), encoding="utf-8")
        result = verify_dataset(path)
        self.assertEqual((result.scene.path, result.walk), (((1, 2, 3),), None))
        for capture in [
            {"coordinate_frame": "floor-aligned output frame, +Z up, units m"},
            {"coordinate_frame": "metres"},
        ]:
            with self.subTest(capture=capture):
                path.write_text(
                    json.dumps({**inventory, "capture": capture}), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    SceneValidationError, r"capture\.coordinate_frame.*\['m'\]"
                ):
                    verify_dataset(path)
        without_units = dict(inventory)
        del without_units["length_units"]
        path.write_text(json.dumps(without_units), encoding="utf-8")
        with self.assertRaisesRegex(SceneValidationError, "use path_sfm"):
            verify_dataset(path)


class DeclaredUnitsTests(unittest.TestCase):
    def test_producer_declarations_read_as_sfm_and_metric_ones_as_m(self) -> None:
        from dataset.scene import declared_length_units

        cases: list[tuple[str, set[str]]] = [
            ("floor-aligned output frame, +Z up, floor z = 0, units sfm", {"sfm"}),
            ("ordo sfm joint: dense stereo, voxel-fused; units sfm", {"sfm"}),
            ("walk mono (mono), units SfM units (scale unknown)", {"sfm"}),
            ("voxel_size 0.0088", set()),
            ("floor-aligned output frame, +Z up, floor z = 0, units m", {"m"}),
            ("units: metres", {"m"}),
            ("scale in meters", {"m"}),
            ("units ft", {"ft"}),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(declared_length_units(text), expected)


if __name__ == "__main__":
    unittest.main()
