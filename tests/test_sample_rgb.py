import json
import os
import tempfile
import unittest
from pathlib import Path
from subprocess import run

SCRIPT = Path(__file__).parents[1] / "scripts" / "sample_rgb.py"


class SampleRgbCliTests(unittest.TestCase):
    def fixture(self, root: Path, *, csv_text: str = "timestamp,frame\n1.0,000000\n1.1,000001\n", packet_json: str = '{"packets":[{"pts_time":"-0.1","flags":"KD_"}]}') -> Path:
        source = root / "sample"
        (source / "depth").mkdir(parents=True)
        for frame_id in (0, 1):
            (source / "depth" / f"{frame_id:06d}.png").touch()
        (source / "odometry.csv").write_text(csv_text)
        bindir = root / "bin"
        bindir.mkdir()
        ffprobe = bindir / "ffprobe"
        ffprobe.write_text("#!/usr/bin/env python3\nimport sys\nif '-show_packets' in sys.argv: print(" + repr(packet_json) + ")\nelse: print('0.0\\n0.1')\n")
        ffprobe.chmod(0o755)
        return source

    def cli(self, source: Path, bindir: Path):
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
        return run(["python3", str(SCRIPT), "--source", str(source), "--audit"], capture_output=True, text=True, env=env)

    def test_audit_cli_reports_counts_and_unverified_candidates_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.fixture(root)
            result = self.cli(source, root / "bin")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["verified_pair_count"], 0)
            self.assertEqual(report["ambiguous_pair_count"], 2)
            self.assertEqual(report["packet_count"], 1)
            self.assertIn("verified RGB/depth alignment", report["deferred"])
            self.assertFalse((source / "rgb_depth_map.json").exists())

    def test_bad_probe_json_fails_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.fixture(root, packet_json="not json")
            result = self.cli(source, root / "bin")
            self.assertEqual(result.returncode, 2)
            self.assertIn("Invalid ffprobe metadata", result.stderr)

    def test_probe_shape_and_missing_required_fields_fail_cli(self):
        for packet_json in ('{"packets":{}}', '{"packets":[{"flags":"K_"}]}'):
            with self.subTest(packet_json=packet_json), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = self.fixture(root, packet_json=packet_json)
                result = self.cli(source, root / "bin")
                self.assertEqual(result.returncode, 2)

    def test_csv_missing_nonfinite_and_short_timestamps_fail_cli(self):
        cases = ["frame\n000000\n", "timestamp,frame\n1.0,000000\nNaN,000001\n", "timestamp,frame\n1.0,000000\n"]
        for csv_text in cases:
            with self.subTest(csv_text=csv_text), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = self.fixture(root, csv_text=csv_text)
                result = self.cli(source, root / "bin")
                self.assertEqual(result.returncode, 2)
                self.assertIn("Invalid odometry.csv", result.stderr)

    def test_audit_does_not_accept_extract_options_or_write_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.fixture(root)
            env = dict(os.environ, PATH=f"{root / 'bin'}:{os.environ['PATH']}")
            result = run(["python3", str(SCRIPT), "--source", str(source), "--output", str(root / "out"), "--allow-ambiguous"], capture_output=True, text=True, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
