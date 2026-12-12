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

    def test_integer_valued_float_frame_id_matches_json_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps({"version": 1, "title": "test", "up_axis": "y", "objects": [{"id": "x", "label": "x", "position_m": [0, 0, 0], "evidence": [{"frame_id": 2.0}]}]}), encoding="utf-8")
            self.assertEqual(load_scene(path).objects[0].evidence[0].frame_id, 2)

    def test_non_integer_valued_frame_id_is_rejected(self) -> None:
        self.assert_rejected_evidence_field("frame_id", 2.5, "integer-valued")

    def test_huge_numeric_coordinate_has_indexed_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text('{"version":1,"title":"x","up_axis":"z","path_m":[[1e10000,0,0]]}', encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, r"path_m\[0\]\[0\].*(finite|range)"):
                load_scene(path)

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

    def assert_rejected_manifest(self, manifest: dict[str, object], message: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, message):
                load_scene(path)

    def test_nonfinite_coordinates_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text('{"version":1,"title":"x","up_axis":"z","path_m":[[NaN,0,0]]}', encoding="utf-8")
            with self.assertRaisesRegex(SceneValidationError, "finite"):
                load_scene(path)


if __name__ == "__main__":
    unittest.main()
