"""Validate the checked-in fixture against the JSON Schema with jsonschema."""
from __future__ import annotations

import json
import unittest
from jsonschema import Draft202012Validator
from jsonschema.validators import extend


from pathlib import Path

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

    def test_frame_id_literal_domain_and_version_type(self) -> None:
        schema = json.loads((ROOT / "schema/scene-v1.schema.json").read_text(encoding="utf-8"))
        integer_validator = extend(Draft202012Validator, type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda checker, value: type(value) is int))
        validator = integer_validator(schema)
        for token in ("9007199254740993.0", "7.0000000000000001", "7.0", "1e0", "-1", "9007199254740992"):
            with self.subTest(token=token):
                manifest = json.loads('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":' + token + '}]}]}' )
                with self.assertRaises(Exception):
                    validator.validate(manifest)
        validator.validate(json.loads('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":9007199254740991}]}]}'))
        for version in (1.0, True):
            with self.subTest(version=version), self.assertRaises(Exception):
                validator.validate({"version": version, "title": "fixture", "up_axis": "z"})

    def test_invalid_axis_is_rejected(self) -> None:
        schema = json.loads((ROOT / "schema/scene-v1.schema.json").read_text(encoding="utf-8"))
        with self.assertRaises(Exception):
            Draft202012Validator(schema).validate({"version": 1, "title": "fixture", "up_axis": "x"})


if __name__ == "__main__":
    unittest.main()
