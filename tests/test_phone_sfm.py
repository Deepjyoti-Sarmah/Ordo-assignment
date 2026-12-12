from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/phone/sfm_pilot.py"


class PhoneSfmCliTests(unittest.TestCase):
    def invoke(self, video: Path, output: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(SCRIPT), str(video), "--output", str(output)], text=True, capture_output=True)

    def test_missing_input_does_not_create_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            result = self.invoke(root / "missing.mp4", output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not exist", result.stderr)
            self.assertFalse(output.exists())

    def test_nonempty_output_is_rejected_without_deleting_contents(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "input.mp4"
            video.touch()
            output = root / "output"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep")
            result = self.invoke(video, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(), "keep")

    def test_unignored_checkout_output_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "input.mp4"
            video.touch()
            output = ROOT / "unignored-smoke-output"
            result = self.invoke(video, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not Git-ignored", result.stderr)
            self.assertFalse(output.exists())

    def test_symlink_to_unignored_checkout_output_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "input.mp4"
            video.touch()
            target = ROOT / "unignored-symlink-target"
            link = root / "output-link"
            link.symlink_to(target, target_is_directory=True)
            result = self.invoke(video, link)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not Git-ignored", result.stderr)
            self.assertFalse(target.exists())

    def test_video_inside_output_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            video = output / "input.mp4"
            video.touch()
            result = self.invoke(video, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must not contain", result.stderr)


if __name__ == "__main__":
    unittest.main()
