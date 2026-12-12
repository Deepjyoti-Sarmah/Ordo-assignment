import json
import tempfile
import unittest
from pathlib import Path

from scene import SceneValidationError, load_scene


class SceneLoaderTests(unittest.TestCase):
    def test_example_is_loadable(self) -> None:
        root = Path(__file__).parent
        scene = load_scene(root / "example/scene.json")
        self.assertEqual((scene.version, scene.up_axis, len(scene.path_m)), (1, "y", 2))

    def test_all_viewer_manifest_fields_and_optional_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "redacted").mkdir()
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps({"version": 1, "title": "fixture", "up_axis": "z", "path_m": [[1, 2, 3]], "objects": [{"id": "id", "label": "label", "position_m": [4, 5, 6], "evidence": [{"frame_id": 7, "caption": "note", "image": "redacted/frame.jpg"}]}], "extra_viewer_metadata": {"source": "synthetic"}}), encoding="utf-8")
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
        self.assert_rejected_manifest({"version": True, "title": "test", "up_axis": "y"}, "version")

    def test_frame_id_uses_exact_safe_json_integer_domain(self) -> None:
        for token in ("9007199254740993.0", "7.0000000000000001", "7.5", "-1", "9007199254740992"):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "scene.json"
                path.write_text('{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":' + token + '}]}]}', encoding="utf-8")
                with self.assertRaisesRegex(SceneValidationError, "frame_id"):
                    load_scene(path)
        for token in ("7.0", "1e0"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "scene.json"
                path.write_text('{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":' + token + '}]}]}', encoding="utf-8")
                self.assertEqual(load_scene(path).objects[0].evidence[0].frame_id, int(token.split(".")[0]) if token == "7.0" else 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text('{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":9007199254740991}]}]}', encoding="utf-8")
            self.assertEqual(load_scene(path).objects[0].evidence[0].frame_id, 9007199254740991)

    def test_huge_numeric_coordinate_has_indexed_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text('{"version":1,"title":"x","up_axis":"z","path_m":[[1e10000,0,0]]}', encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, r"path_m\[0\]\[0\].*(finite|range)"):
                load_scene(path)

    def test_malformed_url_has_actionable_image_field(self) -> None:
        self.assert_rejected_image_path("//[invalid", "evidence\\[0\\].image")

    def test_cyclic_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cycle.jpg").symlink_to("cycle.jpg")
            manifest = root / "scene.json"
            manifest.write_text('{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":1,"image":"cycle.jpg"}]}]}', encoding="utf-8")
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
            manifest.write_text(json.dumps({"version": 1, "title": "test", "up_axis": "z", "objects": [{"id": "x", "label": "x", "position_m": [0, 0, 0], "evidence": [{"frame_id": 1, "image": "leak.jpg"}]}]}), encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, "escapes"):
                load_scene(manifest)

    def assert_rejected_image_path(self, image: str, message: str) -> None:
        self.assert_rejected_evidence_field("image", image, message)

    def assert_rejected_evidence_field(self, field: str, value: object, message: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            manifest = {"version": 1, "title": "test", "up_axis": "z", "objects": [{"id": "x", "label": "x", "position_m": [0, 0, 0], "evidence": [{"frame_id": 1, field: value}]}]}
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, message):
                load_scene(path)

    def test_inventory_fields_are_typed_and_validated(self) -> None:
        def manifest(obj: dict[str, object], ev: dict[str, object]) -> dict[str, object]:
            base_ev: dict[str, object] = {"frame_id": 5, **ev}
            return {"version": 1, "title": "x", "up_axis": "y", "objects": [{"id": "cup-01", "label": "cup", "position_m": [0, 0, 0], "evidence": [base_ev], **obj}]}
        good = manifest({"aabb_m": {"min_m": [0, 0, 0], "max_m": [1, 1, 1]}, "views": 2, "confidence": 0.5, "support": "supported"},
                        {"timestamp_s": 1.5, "bbox_px": [1, 2, 3, 4], "sha256": "a" * 64, "review": "pending_human_review"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(good), encoding="utf-8")
            obj = load_scene(path).objects[0]
            self.assertEqual((obj.aabb_m, obj.views, obj.confidence, obj.support), (((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 2, 0.5, "supported"))
            self.assertEqual((obj.evidence[0].bbox_px, obj.evidence[0].sha256, obj.evidence[0].review), ((1.0, 2.0, 3.0, 4.0), "a" * 64, "pending_human_review"))
        self.assert_rejected_manifest(manifest({"aabb_m": {"min_m": [2, 0, 0], "max_m": [1, 1, 1]}}, {}), "aabb_m")
        self.assert_rejected_manifest(manifest({"views": 0}, {}), "views")
        self.assert_rejected_manifest(manifest({"confidence": 1.5}, {}), "confidence")
        self.assert_rejected_manifest(manifest({}, {"sha256": "ABC"}), "sha256")
        self.assert_rejected_manifest(manifest({}, {"bbox_px": [3, 0, 1, 1]}), "bbox_px")
        self.assert_rejected_manifest(manifest({}, {"review": "approved-by-detector"}), "review")

    def assert_rejected_manifest(self, manifest: dict[str, object], message: str) -> None:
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
                path.write_text('{"version":1,"title":"x","up_axis":"z","path_m":[[' + token + ',0,0]]}', encoding="utf-8")
                result = subprocess.run([sys.executable, str(Path(__file__).parent / "verify.py"), str(path)], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)

    def test_symlink_cycle_before_missing_leaf_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a").symlink_to("b")
            (root / "b").symlink_to("a")
            manifest = root / "scene.json"
            manifest.write_text('{"version":1,"title":"x","up_axis":"z","objects":[{"id":"x","label":"x","position_m":[0,0,0],"evidence":[{"frame_id":1,"image":"a/missing.jpg"}]}]}', encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, "image"):
                load_scene(manifest)

    def test_nonfinite_coordinates_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text('{"version":1,"title":"x","up_axis":"z","path_m":[[NaN,0,0]]}', encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, "invalid JSON numeric constant"):
                load_scene(path)


if __name__ == "__main__":
    unittest.main()
