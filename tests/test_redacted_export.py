import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts/privacy/stage_to_export.py"


class RedactedExportTests(unittest.TestCase):
    def test_explicit_approval_exports_visibly_masked_synthetic_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            restricted, reviewed, export = (root / name for name in ("restricted", "reviewed", "export"))
            restricted.mkdir(); reviewed.mkdir()
            raw = b"P3\\n4 2\\n255\\n" + b"255 255 255 " * 8
            (restricted / "source.ppm").write_bytes(raw)
            # Tiny PPM fixture: large solid masks visibly cover synthetic face/person regions.
            redacted = b"P3\n4 2\n255\n" + b"255 0 0 " * 4 + b"0 0 0 " * 4
            (reviewed / "derivative.ppm").write_bytes(redacted)
            approval = root / "approval.json"
            approval.write_text(json.dumps({"approvals": [{"source_id": "frame-001", "derivative_id": "redacted-001", "source": "source.ppm", "derivative": "derivative.ppm", "approved": True, "expected_sha256": hashlib.sha256(redacted).hexdigest()}]}))
            subprocess.run([sys.executable, str(SCRIPT), "--restricted", str(restricted), "--reviewed", str(reviewed), "--export", str(export), "--approval", str(approval)], check=True)
            self.assertEqual((export / "redacted-001.ppm").read_bytes(), redacted)
            manifest = json.loads((export / "manifest.json").read_text())
            self.assertEqual(manifest["assets"][0]["source_id"], "frame-001")
            self.assertNotIn(str(root), (export / "manifest.json").read_text())
            self.assertFalse((export / "source.ppm").exists())
            self.assertTrue((export / "redacted-001.ppm").exists())

    def _release(self, root: Path, approvals: list[dict[str, object]]) -> subprocess.CompletedProcess[bytes]:
        approval = root / "approval.json"
        approval.write_text(json.dumps({"approvals": approvals}))
        return subprocess.run([sys.executable, str(SCRIPT), "--restricted", str(root / "r"), "--reviewed", str(root / "v"), "--export", str(root / "out"), "--approval", str(approval)], capture_output=True)

    def test_keeps_jpeg_suffix_of_reviewed_derivative(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "r").mkdir(); (root / "v").mkdir()
            (root / "r/frame.jpg").write_bytes(b"raw jpeg bytes")
            redacted = b"blurred jpeg bytes"; (root / "v/frame.jpg").write_bytes(redacted)
            result = self._release(root, [{"source_id": "f1", "derivative_id": "d1", "source": "frame.jpg", "derivative": "frame.jpg", "approved": True, "expected_sha256": hashlib.sha256(redacted).hexdigest()}])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "out/d1.jpg").read_bytes(), redacted)

    def test_rejects_two_approvals_for_the_same_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "r").mkdir(); (root / "v").mkdir()
            (root / "r/s.png").write_bytes(b"raw")
            redacted = b"blurred"; (root / "v/d.png").write_bytes(redacted)
            digest = hashlib.sha256(redacted).hexdigest()
            result = self._release(root, [
                {"source_id": "s1", "derivative_id": "d1", "source": "s.png", "derivative": "d.png", "approved": True, "expected_sha256": digest},
                {"source_id": "s2", "derivative_id": "d2", "source": "s.png", "derivative": "d.png", "approved": True, "expected_sha256": digest},
            ])
            self.assertEqual(result.returncode, 2)
            self.assertFalse((root / "out").exists())

    def test_cli_rejects_derivative_replaced_after_approval(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); restricted = root / "r"; reviewed = root / "v"
            restricted.mkdir(); reviewed.mkdir()
            (restricted / "s").write_bytes(b"original raw")
            approved = b"reviewed derivative"; (reviewed / "d.png").write_bytes(approved)
            mapping = {"source_id": "s", "derivative_id": "d", "source": "s", "derivative": "d.png", "approved": True, "expected_sha256": hashlib.sha256(approved).hexdigest()}
            approval = root / "a.json"; approval.write_text(json.dumps({"approvals": [mapping]}))
            driver = """import importlib.util, pathlib, sys\nspec=importlib.util.spec_from_file_location('exporter',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\noriginal=m.safe_file\ndef replace(root, relative):\n p=original(root, relative)\n if root.name == 'v': p.write_bytes(b'attacker replacement')\n return p\nm.safe_file=replace\nsys.argv=['exporter','--restricted',sys.argv[2],'--reviewed',sys.argv[3],'--export',sys.argv[4],'--approval',sys.argv[5]]\nraise SystemExit(m.main())\n"""
            result = subprocess.run([sys.executable, "-c", driver, str(SCRIPT), str(restricted), str(reviewed), str(root / "out"), str(approval)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / "out").exists())

    def test_rejects_empty_approval_list(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); restricted = root / "r"; reviewed = root / "v"
            restricted.mkdir(); reviewed.mkdir()
            approval = root / "a.json"; approval.write_text('{"approvals": []}')
            result = subprocess.run([sys.executable, str(SCRIPT), "--restricted", str(restricted), "--reviewed", str(reviewed), "--export", str(root / "out"), "--approval", str(approval)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_rejects_same_raw_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); restricted = root / "r"; reviewed = root / "v"
            restricted.mkdir(); reviewed.mkdir()
            data = b"same image bytes"
            (restricted / "s").write_bytes(data); (reviewed / "d").write_bytes(data)
            mapping = {"source_id": "s", "derivative_id": "d", "source": "s", "derivative": "d", "approved": True}
            approval = root / "a.json"; approval.write_text(json.dumps({"approvals": [mapping]}))
            result = subprocess.run([sys.executable, str(SCRIPT), "--restricted", str(restricted), "--reviewed", str(reviewed), "--export", str(root / "out"), "--approval", str(approval)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_rejects_unapproved_and_traversal(self) -> None:
        for field, value, approved in (("source", "../secret", True), ("approved", False, False)):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); restricted = root / "r"; reviewed = root / "v"
                restricted.mkdir(); reviewed.mkdir()
                (restricted / "s").write_text("source"); (reviewed / "d").write_text("masked")
                mapping = {"source_id": "s1", "derivative_id": "d1", "source": "s", "derivative": "d", "approved": True}
                mapping[field] = value
                approval = root / "a.json"; approval.write_text(json.dumps({"approvals": [mapping]}))
                result = subprocess.run([sys.executable, str(SCRIPT), "--restricted", str(restricted), "--reviewed", str(reviewed), "--export", str(root / "out"), "--approval", str(approval)], capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
