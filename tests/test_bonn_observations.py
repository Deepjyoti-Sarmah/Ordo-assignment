from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from scripts.benchmark.bonn_observations import LedgerError, build_ledger

SCRIPT = Path(__file__).parents[1] / "scripts/benchmark/bonn_observations.py"


def make_sequence(
    root: Path, rgb: str, depth: str, poses: str
) -> tuple[Path, Path, Path]:
    (root / "rgb.txt").write_text(rgb, encoding="utf-8")
    (root / "depth.txt").write_text(depth, encoding="utf-8")
    (root / "groundtruth.txt").write_text(poses, encoding="utf-8")
    return root / "rgb.txt", root / "depth.txt", root / "groundtruth.txt"


class BonnObservationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_ledger_associates_one_to_one_and_keeps_pose_timing_independent(
        self,
    ) -> None:
        paths = make_sequence(
            self.root,
            "# rgb\n1.000 rgb/a.png\n2 rgb/b.png\n",
            "1.04 depth/a.png\n2.02 depth/b.png\n",
            "1.5 0 0 0 0 0 0 1\n",
        )
        ledger = build_ledger(*paths, deadline_seconds=Decimal("0.05"))
        first, second = ledger.associations
        assert first.depth is not None
        self.assertEqual(first.depth.path, "depth/a.png")
        self.assertEqual(second.delta_seconds, "0.02")
        self.assertEqual(ledger.poses[0].qw, "1")
        self.assertEqual(ledger.unmatched_depth, ())

    def test_each_depth_is_used_once_and_leftovers_stay_visible(self) -> None:
        # Both RGB frames are nearest to depth 1.0; the second must not reuse it.
        paths = make_sequence(
            self.root, "1.0 r1.png\n1.01 r2.png\n", "1.0 d1.png\n5.0 d2.png\n", ""
        )
        ledger = build_ledger(*paths, deadline_seconds=Decimal("0.1"))
        self.assertIsNotNone(ledger.associations[0].depth)
        self.assertIsNone(ledger.associations[1].depth)
        self.assertEqual([entry.path for entry in ledger.unmatched_depth], ["d2.png"])

    def test_tied_candidates_are_rejected(self) -> None:
        paths = make_sequence(self.root, "1 r.png\n", "0.9 d1.png\n1.1 d2.png\n", "")
        with self.assertRaisesRegex(LedgerError, "tied"):
            build_ledger(*paths, deadline_seconds=Decimal("0.2"))

    def test_numerically_equal_timestamps_are_duplicates(self) -> None:
        paths = make_sequence(self.root, "1.0 a.png\n1.00 b.png\n", "", "")
        with self.assertRaisesRegex(LedgerError, "rgb.txt:2: duplicate"):
            build_ledger(*paths, deadline_seconds=Decimal("1"))

    def test_unsafe_asset_and_nonfinite_timestamp_rejected(self) -> None:
        paths = make_sequence(self.root, "1 ../secret\n", "", "")
        with self.assertRaisesRegex(LedgerError, "safe relative"):
            build_ledger(*paths, deadline_seconds=Decimal("1"))
        paths = make_sequence(self.root, "NaN rgb.png\n", "", "")
        with self.assertRaisesRegex(LedgerError, "finite"):
            build_ledger(*paths, deadline_seconds=Decimal("1"))

    def test_symlink_escaping_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            (self.root / "link.png").symlink_to(Path(outside) / "secret.png")
            paths = make_sequence(self.root, "1 link.png\n", "", "")
            with self.assertRaisesRegex(LedgerError, "outside sequence root"):
                build_ledger(*paths, deadline_seconds=Decimal("1"))

    def test_cli_writes_json_and_reports_missing_assets(self) -> None:
        paths = make_sequence(self.root, "1 rgb.png\n", "1 depth.png\n", "")
        output = self.root / "ledger.json"
        command = [
            sys.executable,
            str(SCRIPT),
            "--rgb",
            str(paths[0]),
            "--depth",
            str(paths[1]),
        ]
        command += [
            "--groundtruth",
            str(paths[2]),
            "--deadline-seconds",
            "0",
            "--output",
            str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(output.read_text(encoding="utf-8"))
        association = data["rgb_depth_associations"][0]
        self.assertFalse(association["rgb"]["available"])
        self.assertEqual(association["delta_seconds"], "0")
        self.assertIn("independent", data["pose_semantics"])

    def test_cli_rejects_negative_deadline_without_traceback(self) -> None:
        paths = make_sequence(self.root, "1 rgb.png\n", "", "")
        command = [
            sys.executable,
            str(SCRIPT),
            "--rgb",
            str(paths[0]),
            "--depth",
            str(paths[1]),
        ]
        command += [
            "--groundtruth",
            str(paths[2]),
            "--deadline-seconds",
            "-1",
            "--output",
            str(self.root / "o.json"),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-negative", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
