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
            out = root.parent / f"{root.name}-preview.ply"
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            rows = out.read_text().split("end_header\n")[1].splitlines()
            self.assertEqual(rows[0].split()[:3], ["-0", "-2", "-0"])
            self.assertAlmostEqual(float(rows[1].split()[0]), 0, places=6)
            self.assertAlmostEqual(float(rows[1].split()[1]), 1, places=6)
            self.assertIn("2/3", run.stdout)
            self.assertIn("unscaled arbitrary SfM units", run.stdout)

    def test_existing_output_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_minimal_run(root)
            out = root.parent / f"{root.name}-existing.ply"
            out.write_text("keep me")
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("refusing to overwrite", run.stderr)
            self.assertEqual(out.read_text(), "keep me")

    def test_output_inside_run_or_through_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            self._write_minimal_run(root)
            inside = root / "frames.json"
            original = inside.read_text()
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(inside)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(inside.read_text(), original)
            alias = Path(temp) / "alias"
            alias.symlink_to(root, target_is_directory=True)
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(alias / "new.ply")], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("outside the input run", run.stderr)

    @staticmethod
    def _write_minimal_run(root: Path) -> None:
        (root / "model.txt").mkdir(exist_ok=True)
        (root / "frames.json").write_text(json.dumps([{"image": "one.jpg", "source_time_seconds": 1}]))
        (root / "registration.json").write_text(json.dumps({"model_coverage": [{"image": "one.jpg", "source_time_seconds": 1}]}))
        (root / "model.txt/images.txt").write_text("1 1 0 0 0 0 0 0 1 one.jpg\n\n")

    def test_invalid_names_and_times_are_rejected(self) -> None:
        cases = [
            ([{"image": "", "source_time_seconds": 1}], "[]"),
            ([{"image": "one.jpg", "source_time_seconds": -1}], "[]"),
            ([{"image": "one.jpg", "source_time_seconds": 1}], '{"model_coverage":[{"image":"one.jpg","source_time_seconds":1e999}]}'),
        ]
        for frames, registration in cases:
            with self.subTest(frames=frames, registration=registration), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "model.txt").mkdir()
                (root / "frames.json").write_text(json.dumps(frames))
                (root / "registration.json").write_text(registration)
                out = root.parent / f"{root.name}-invalid.ply"
                run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertFalse(out.exists())

    def test_timestamp_exact_type_and_huge_numbers(self) -> None:
        for frame_time, registration_time in [(2**53, 2**53 + 1), (10**400, 10**400)]:
            with self.subTest(frame_time=str(frame_time)[:20]), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self._write_minimal_run(root)
                (root / "frames.json").write_text(json.dumps([{"image":"one.jpg", "source_time_seconds":frame_time}]))
                (root / "registration.json").write_text(json.dumps({"model_coverage":[{"image":"one.jpg", "source_time_seconds":registration_time}]}))
                out = root.parent / f"{root.name}-bad-time.ply"
                run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertFalse(out.exists())

    def test_point_rows_validate_fields_and_preserve_source_context(self) -> None:
        cases = ["0 1 2 3 1 2 3 0.1 1 2", "1 1 2 3 1 2 3 -1 1 2", "1 1 2 3 1 2 3 0.1 -1 2"]
        for point in cases:
            with self.subTest(point=point), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self._write_minimal_run(root)
                (root / "model.txt/points3D.txt").write_text(point + "\\n")
                out = root.parent / f"{root.name}-bad-point.ply"
                run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out), "--points"], capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn("points3D.txt:1", run.stderr)
                self.assertFalse(out.exists())

    def test_unignored_output_through_symlink_parent_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            base = Path(temp)
            root = base / "run"
            root.mkdir()
            self._write_minimal_run(root)
            alias = base / "alias"
            destination = base / "destination"
            destination.mkdir()
            alias.symlink_to(destination, target_is_directory=True)
            out = alias / "new.json"
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("unignored Git output path", run.stderr)
            self.assertFalse((destination / "new.json").exists())

    def test_mismatched_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "frames.json").write_text("[]")
            (root / "registration.json").write_text('{"model_coverage": []}')
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(root / "out.ply")], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("cannot read poses", run.stderr)

    def test_manifest_mismatch_names_are_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_minimal_run(root)
            (root / "registration.json").write_text(json.dumps({"model_coverage": [{"image": "other.jpg", "source_time_seconds": 1}]}))
            out = root.parent / f"{root.name}-mismatch.ply"
            run = subprocess.run([sys.executable, str(SCRIPT), str(root), "--output", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("registration-only=['other.jpg']", run.stderr)
            self.assertIn("pose-only=['one.jpg']", run.stderr)


if __name__ == "__main__":
    unittest.main()
