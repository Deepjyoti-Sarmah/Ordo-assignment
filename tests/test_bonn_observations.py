from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from scripts.benchmark.bonn_observations import LedgerError, build_ledger


class BonnObservationTests(unittest.TestCase):
    def make_sequence(self, root: Path, rgb: str, depth: str, poses: str) -> tuple[Path, Path, Path]:
        (root / "rgb.txt").write_text(rgb, encoding="utf-8")
        (root / "depth.txt").write_text(depth, encoding="utf-8")
        (root / "groundtruth.txt").write_text(poses, encoding="utf-8")
        return root / "rgb.txt", root / "depth.txt", root / "groundtruth.txt"

    def test_ledger_associates_one_to_one_and_keeps_pose_timing_independent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self.make_sequence(root, "# rgb\n1.000 rgb/a.png\n2 rgb/b.png\n",
                "1.04 depth/a.png\n2.02 depth/b.png\n",
                "1.5 0 0 0 0 0 0 1\n")
            ledger = build_ledger(*paths, deadline_seconds=Decimal("0.05"))
            self.assertEqual(ledger["rgb_depth_associations"][0]["depth"]["path"], "depth/a.png")
            self.assertEqual(ledger["rgb_depth_associations"][1]["delta_seconds"], "0.02")
            self.assertIn("independent", ledger["pose_semantics"])
            self.assertEqual(ledger["poses"][0]["qw"], "1")

    def test_tied_candidates_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.make_sequence(Path(tmp), "1 r.png\n", "0.9 d1.png\n1.1 d2.png\n", "")
            with self.assertRaisesRegex(LedgerError, "tied"):
                build_ledger(*paths, deadline_seconds=Decimal("0.2"))

    def test_unsafe_asset_and_nonfinite_timestamp_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.make_sequence(Path(tmp), "1 ../secret\n", "", "")
            with self.assertRaisesRegex(LedgerError, "safe relative"):
                build_ledger(*paths, deadline_seconds=Decimal("1"))
            paths = self.make_sequence(Path(tmp), "NaN rgb.png\n", "", "")
            with self.assertRaisesRegex(LedgerError, "finite"):
                build_ledger(*paths, deadline_seconds=Decimal("1"))

    def test_cli_writes_json_and_reports_missing_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self.make_sequence(root, "1 rgb.png\n", "1 depth.png\n", "")
            output = root / "ledger.json"
            script = Path(__file__).parents[1] / "scripts/benchmark/bonn_observations.py"
            result = subprocess.run([sys.executable, str(script), "--rgb", str(paths[0]),
                "--depth", str(paths[1]), "--groundtruth", str(paths[2]),
                "--deadline-seconds", "0", "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(data["rgb_depth_associations"][0]["rgb"]["available"])
            self.assertEqual(data["rgb_depth_associations"][0]["delta_seconds"], "0")


if __name__ == "__main__":
    unittest.main()
