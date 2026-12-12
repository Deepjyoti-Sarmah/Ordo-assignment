"""Validate the checked-in fixture against the JSON Schema with jsonschema."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).parent


class SceneSchemaTests(unittest.TestCase):
    def test_example_validates_against_v1_schema(self) -> None:
        schema = json.loads((ROOT / "schema/scene-v1.schema.json").read_text(encoding="utf-8"))
        manifest = json.loads((ROOT / "example/scene.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(manifest)

    def test_viewer_minimum_manifest_validates(self) -> None:
        schema = json.loads((ROOT / "schema/scene-v1.schema.json").read_text(encoding="utf-8"))
        manifest = {"version": 1, "title": "fixture", "up_axis": "z", "path_m": [[0, 0, 0]], "objects": [{"id": "id", "label": "label", "position_m": [0, 0, 0], "evidence": [{"frame_id": 2, "caption": "proof"}]}]}
        Draft202012Validator(schema).validate(manifest)

    def test_integer_valued_float_frame_id_is_valid_json_schema_integer(self) -> None:
        schema = json.loads((ROOT / "schema/scene-v1.schema.json").read_text(encoding="utf-8"))
        manifest = {"version": 1, "title": "fixture", "up_axis": "z", "objects": [{"id": "id", "label": "label", "position_m": [0, 0, 0], "evidence": [{"frame_id": 2.0}]}]}
        Draft202012Validator(schema).validate(manifest)

    def test_invalid_axis_is_rejected(self) -> None:
        schema = json.loads((ROOT / "schema/scene-v1.schema.json").read_text(encoding="utf-8"))
        with self.assertRaises(Exception):
            Draft202012Validator(schema).validate({"version": 1, "title": "fixture", "up_axis": "x"})


if __name__ == "__main__":
    unittest.main()
