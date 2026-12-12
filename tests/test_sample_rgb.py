import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("sample_rgb", Path(__file__).parents[1] / "scripts" / "sample_rgb.py")
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class SampleRgbTests(unittest.TestCase):
    def test_fails_closed_before_media_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "depth").mkdir()
            (root / "depth" / "000000.png").touch()
            with patch.object(module, "run", return_value='{"packets": [{"pts_time": "-0.066667"}]}'):
                with self.assertRaisesRegex(ValueError, "unverified"):
                    module.extract(root, root / "out")
            self.assertFalse((root / "out").exists())

    def test_nonempty_output_is_rejected_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "depth").mkdir()
            (root / "depth" / "000000.png").touch()
            output = root / "out"
            output.mkdir()
            marker = output / "old.png"
            marker.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "must be empty"):
                module.extract(root, output, allow_ambiguous=True)
            self.assertEqual(marker.read_bytes(), b"keep")

    def test_audit_reports_hypotheses_without_writes_or_verified_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "depth").mkdir()
            (source / "depth" / "000000.png").touch()
            (source / "odometry.csv").write_text("timestamp, frame\n1.0, 000000\n1.1, 000001\n")
            with patch.object(module, "run", side_effect=['{"packets":[{"pts_time":"-0.066667","flags":"K_"}]}', "0.000000\n"]):
                report = module.inspect(source)
            self.assertEqual(report["verified_pair_count"], 0)
            self.assertEqual(report["ambiguous_pair_count"], 1)
            self.assertEqual(len(report["hypotheses"]), 3)
            self.assertFalse((source / "rgb_depth_map.json").exists())

    def test_fixture_selection_and_uncertainty_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "sample", root / "local-output"
            (source / "depth").mkdir(parents=True)
            for frame_id in (0, 2, 1):
                (source / "depth" / f"{frame_id:06d}.png").touch()
            calls = []
            def fake_run(args):
                calls.append(args)
                if args[0] == "ffprobe" and "-show_packets" in args:
                    return json.dumps({"packets": [{"pts_time": "-0.066667"}, {"pts_time": "0.000000"}, {"pts_time": "0.066667"}]})
                if args[0] == "ffprobe":
                    return "0.000000,0.000000\n0.066667,0.066667\n"
                output.mkdir(exist_ok=True)
                (output / "000000.png").touch()
                (output / "000001.png").touch()
                return ""
            with patch.object(module, "run", side_effect=fake_run):
                self.assertEqual(module.extract(source, output, allow_ambiguous=True), 2)
            report = json.loads((output / "rgb_depth_map.json").read_text())
            self.assertEqual(report["depth_ids"], 3)
            self.assertEqual([row["candidate_depth_id_by_retained_packet_ordinal"] for row in report["frames"]], [0, 1])
            self.assertTrue(all(row["association"] == "ambiguous_unverified" for row in report["frames"]))
            self.assertEqual(report["frames"][0]["decoded_pts_seconds"], "0.000000")
            self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
