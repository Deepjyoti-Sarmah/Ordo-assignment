import json
import tempfile
import unittest
from pathlib import Path

from scene import load_scene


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
        self.assert_rejected_image_path("../private.jpg")
        self.assert_rejected_image_path("nested/../../private.jpg")

    def test_symlink_image_path_cannot_escape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            root.mkdir()
            outside = Path(directory) / "secret.jpg"
            outside.touch()
            (root / "leak.jpg").symlink_to(outside)
            manifest = root / "scene.json"
            manifest.write_text(json.dumps({"version": 1, "title": "test", "up_axis": "z", "objects": [{"id": "x", "label": "x", "position_m": [0, 0, 0], "evidence": [{"frame_id": 1, "image": "leak.jpg"}]}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_scene(manifest)

    def assert_rejected_image_path(self, image: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps({"version": 1, "title": "test", "up_axis": "z", "objects": [{"id": "x", "label": "x", "position_m": [0, 0, 0], "evidence": [{"frame_id": 1, "image": image}]}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_scene(path)

    def test_nonfinite_coordinates_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text('{"version":1,"title":"x","up_axis":"z","path_m":[[NaN,0,0]]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite"):
                load_scene(path)


if __name__ == "__main__":
    unittest.main()
