import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark.reference_inventory import inventory_ply


class ReferenceInventoryTests(unittest.TestCase):
    def write_ply(self, body: bytes) -> Path:
        temporary = tempfile.NamedTemporaryFile(delete=False)
        temporary.write(body)
        temporary.close()
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        return Path(temporary.name)

    @staticmethod
    def valid(*, rows: bytes = b"-1 2 3 255\n4 -5 6 0\n") -> bytes:
        return (b"ply\nformat ascii 1.0\ncomment sample\nobj_info demo\nelement vertex 2\n"
                b"property float x\nproperty float y\nproperty float z\nproperty uchar red\nend_header\n" + rows)

    def test_cli_supports_published_scalar_vertex_header_and_digest(self) -> None:
        content = (b"ply\nformat ascii 1.0\ncomment fixture\nobj_info generated\nelement vertex 1\n"
                   b"property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                   b"property uchar green\nproperty uchar blue\nproperty float scalar_Scalar_field\n"
                   b"end_header\n1.25 -2 3 255 128 0 0.75\n")
        path = self.write_ply(content)
        result = subprocess.run([sys.executable, "scripts/benchmark/reference_inventory.py", str(path)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["minimum_xyz"], [1.25, -2.0, 3.0])
        self.assertEqual(report["maximum_xyz"], [1.25, -2.0, 3.0])
        self.assertEqual(report["sha256"], hashlib.sha256(content).hexdigest())

    def test_rejects_duplicate_format_and_preceding_element_with_path_line(self) -> None:
        for header in (b"format ascii 1.0\nformat ascii 1.0\n", b"element face 0\nformat ascii 1.0\n"):
            path = self.write_ply(b"ply\n" + header + b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n")
            result = subprocess.run([sys.executable, "scripts/benchmark/reference_inventory.py", str(path)], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(str(path), result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_every_declared_scalar_is_strictly_validated(self) -> None:
        path = self.write_ply(self.valid(rows=b"1 2 3 256\n4 5 6 0\n"))
        with self.assertRaisesRegex(ValueError, "uchar scalar"):
            inventory_ply(path)

    def test_nul_after_eof_is_trailing_data(self) -> None:
        path = self.write_ply(self.valid() + b"\x00")
        with self.assertRaisesRegex(ValueError, "unexpected bytes"):
            inventory_ply(path)

    def test_malformed_record_and_nonfinite_field_fail(self) -> None:
        for row, expected in ((b"1 2 3 1.5\n4 5 6 0\n", "uchar scalar"), (b"nan 2 3 0\n4 5 6 0\n", "invalid float")):
            with self.subTest(expected=expected):
                path = self.write_ply(self.valid(rows=row))
                with self.assertRaisesRegex(ValueError, expected):
                    inventory_ply(path)


if __name__ == "__main__":
    unittest.main()
