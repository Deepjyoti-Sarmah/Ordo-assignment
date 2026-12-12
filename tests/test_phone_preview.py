from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/phone/preview.py"


class PhonePreviewTests(unittest.TestCase):
    def test_ordered_centres_and_cli_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "model.txt").mkdir()
            # 90-degree Z rotation: camera centre = -R^T t; t=(1,0,0) -> (0,1,0).
            (root / "model.txt/images.txt").write_text(
                "1 0.7071067811865476 0 0 0.7071067811865475 1 0 0 1 later.jpg\n"
                "100.25 80 16 200.5 180 -1\n"
                "2 1 0 0 0 0 2 0 1 first.jpg\n\n", encoding="utf-8")
            (root / "frames.json").write_text(json.dumps([
                {"image":"later.jpg", "source_time_seconds":2},
                {"image":"first.jpg", "source_time_seconds":1},
                {"image":"missing.jpg", "source_time_seconds":3}]))
            (root / "registration.json").write_text(json.dumps({"model_coverage":[
                {"image":"later.jpg", "source_time_seconds":2},
                {"image":"first.jpg", "source_time_seconds":1}]}))
            out = root / "preview.ply"
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            rows = out.read_text().split("end_header\n")[1].splitlines()
            self.assertEqual(rows[0].split()[:3], ["-0", "-2", "-0"])
            self.assertAlmostEqual(float(rows[1].split()[0]), 0, places=6)
            self.assertAlmostEqual(float(rows[1].split()[1]), 1, places=6)
            self.assertIn("2/3", run.stdout)
            self.assertIn("unscaled arbitrary SfM units", run.stdout)

    def test_mismatched_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "frames.json").write_text("[]")
            (root / "registration.json").write_text('{"model_coverage": []}')
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(root / "out.ply")], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("cannot read poses", run.stderr)


if __name__ == "__main__":
    unittest.main()
