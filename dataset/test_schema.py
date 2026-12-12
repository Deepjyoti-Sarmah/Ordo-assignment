"""Validate the checked-in fixture against the JSON Schema with jsonschema."""
from __future__ import annotations

import unittest
from jsonschema import Draft202012Validator
from jsonschema.validators import extend
from pathlib import Path

from scene import decode_json, exact_integer

ROOT = Path(__file__).parent


def schema_validator(schema: object) -> Draft202012Validator:
    """Require exact JSON integer tokens, matching the scene loader contract."""
    validator_type = extend(
        Draft202012Validator,
        type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
            "integer", lambda checker, value: exact_integer(value) is not None
        ),
    )
    return validator_type(schema)


def decode_schema(path: Path) -> object:
    return decode_json(path.read_text(encoding="utf-8"))


class SceneSchemaTests(unittest.TestCase):
    def test_example_validates_against_v1_schema(self) -> None:
        schema = decode_schema(ROOT / "schema/scene-v1.schema.json")
        manifest = decode_json((ROOT / "example/scene.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        schema_validator(schema).validate(manifest)

    def test_viewer_minimum_manifest_validates(self) -> None:
        schema = decode_schema(ROOT / "schema/scene-v1.schema.json")
        manifest = {"version": 1, "title": "fixture", "up_axis": "z", "path_m": [[0, 0, 0]], "objects": [{"id": "id", "label": "label", "position_m": [0, 0, 0], "evidence": [{"frame_id": 2, "caption": "proof"}]}]}
        schema_validator(schema).validate(manifest)

    def test_frame_id_literal_domain_and_version_type(self) -> None:
        schema = decode_schema(ROOT / "schema/scene-v1.schema.json")
        validator = schema_validator(schema)
        for token in ("9007199254740993.0", "7.0000000000000001", "-1", "9007199254740992"):
            with self.subTest(token=token):
                manifest = decode_json('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":' + token + '}]}]}' )
                with self.assertRaises(Exception):
                    validator.validate(manifest)
        for token in ("7.0", "1e0"):
            manifest = decode_json('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":' + token + '}]}]}')
            with self.subTest(integral_token=token):
                validator.validate(manifest)
        fractional = decode_json('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":7.0000000000000001}]}]}')
        with self.assertRaises(Exception):
            validator.validate(fractional)
        valid_boundary = decode_json('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":9007199254740991}]}]}')
        validator.validate(valid_boundary)
        for token in ("7", "1e0"):
            manifest = decode_json('{"version":1,"title":"fixture","up_axis":"z","objects":[{"id":"id","label":"label","position_m":[0,0,0],"evidence":[{"frame_id":' + token + '}]}]}')
            with self.subTest(integral_token=token):
                validator.validate(manifest)
        for version in (1.0, True):
            with self.subTest(version=version), self.assertRaises(Exception):
                validator.validate({"version": version, "title": "fixture", "up_axis": "z"})

    def test_invalid_axis_is_rejected(self) -> None:
        schema = decode_schema(ROOT / "schema/scene-v1.schema.json")
        with self.assertRaises(Exception):
            schema_validator(schema).validate({"version": 1, "title": "fixture", "up_axis": "x"})


if __name__ == "__main__":
    unittest.main()
