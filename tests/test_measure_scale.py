from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_scale.py"


class MeasureScaleCliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(SCRIPT), *args], text=True, capture_output=True, check=False)

    def fixture(self) -> list[str]:
        return [
            "--endpoint", "a,0,0,0", "--endpoint", "b,2,0,0",
            "--endpoint", "c,10,0,0", "--endpoint", "d,12,0,0",
            "--endpoint", "e,20,0,0", "--endpoint", "f,22.4,0,0",
            "--endpoint", "g,30,0,0", "--endpoint", "h,36,0,0",
            "--fit", "fit,a,b,4",
            "--check", "short,c,d,4", "--check", "mid,e,f,4.4", "--check", "long,g,h,12",
            "--return-state", "unmeasured", "--return-reason", "no independently confirmed same-location return",
        ]

    def test_reports_scale_in_metres_per_model_unit_and_errors(self) -> None:
        result = self.run_cli(*self.fixture())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Scale: 2.000000000 m/model-unit", result.stdout)
        self.assertNotIn("model-unit/m", result.stdout)
        self.assertIn("Check short: signed_error_cm=+0.000", result.stdout)
        self.assertIn("Check mid: signed_error_cm=+40.000 absolute_error_cm=40.000", result.stdout)
        self.assertIn("Check long: signed_error_cm=+0.000", result.stdout)
        self.assertIn("Drift: unmeasured", result.stdout)

    def metric_fixture(self) -> list[str]:
        return [
            "--endpoint", "c,10,0,0", "--endpoint", "d,12,0,0",
            "--endpoint", "e,20,0,0", "--endpoint", "f,22.4,0,0",
            "--endpoint", "g,30,0,0", "--endpoint", "h,36.1,0,0",
            "--metric",
            "--check", "short,c,d,2", "--check", "mid,e,f,2.5", "--check", "long,g,h,6",
            "--return-state", "unmeasured", "--return-reason", "not verified",
        ]

    def test_metric_map_checks_tape_without_fitting_scale(self) -> None:
        result = self.run_cli(*self.metric_fixture())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Scale: 1.000000000 m/model-unit (metric map; no tape used for fit)", result.stdout)
        self.assertIn("Check short: signed_error_cm=+0.000", result.stdout)
        self.assertIn("Check mid: signed_error_cm=-10.000 absolute_error_cm=10.000", result.stdout)
        self.assertIn("Check long: signed_error_cm=+10.000 absolute_error_cm=10.000", result.stdout)

    def test_metric_and_fit_are_exclusive_and_one_is_required(self) -> None:
        both = self.run_cli(*self.metric_fixture(), "--endpoint", "a,0,0,0", "--endpoint", "b,1,0,0", "--fit", "fit,a,b,1")
        self.assertEqual(both.returncode, 2)
        args = self.metric_fixture()
        args.remove("--metric")
        neither = self.run_cli(*args)
        self.assertEqual(neither.returncode, 2)

    def test_malformed_fit_reports_error_without_traceback(self) -> None:
        args = self.fixture()
        args[args.index("fit,a,b,4")] = "fit,a,b"
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_rejects_repeated_fit(self) -> None:
        args = self.fixture()
        args.extend(["--fit", "again,a,b,4"])
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("exactly one --fit", result.stderr)

    def test_rejects_empty_or_duplicate_endpoint_ids(self) -> None:
        for replacement in (",0,0,0", "a,1,0,0"):
            with self.subTest(replacement=replacement):
                args = self.fixture()
                args[args.index("a,0,0,0")] = replacement
                if replacement == "a,1,0,0":
                    args[args.index("c,10,0,0")] = "a,10,0,0"
                result = self.run_cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue("ID" in result.stderr or "unique" in result.stderr)

    def test_rejects_coincident_fit_and_check_endpoints(self) -> None:
        args = self.fixture()
        args[args.index("fit,a,b,4")] = "fit,a,a,4"
        fit_result = self.run_cli(*args)
        self.assertEqual(fit_result.returncode, 2)
        self.assertIn("distinct", fit_result.stderr)

        args = self.fixture()
        args[args.index("short,c,d,4")] = "short,c,c,4"
        check_result = self.run_cli(*args)
        self.assertEqual(check_result.returncode, 2)
        self.assertIn("distinct", check_result.stderr)

    def test_rejects_check_reuse_of_fit_endpoint(self) -> None:
        args = self.fixture()
        args[args.index("short,c,d,4")] = "short,a,d,4"
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("disjoint", result.stderr)

    def test_rejects_nonfinite_coordinate(self) -> None:
        args = self.fixture()
        args[args.index("a,0,0,0")] = "a,nan,0,0"
        result = self.run_cli(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("finite", result.stderr)

    def test_requires_check_strictly_longer_than_five_metres(self) -> None:
        args = self.fixture()
        args[args.index("long,g,h,12")] = "long,g,h,5"
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("exceed 5 m", result.stderr)

    def test_rejects_difference_and_scale_overflow_without_traceback(self) -> None:
        args = self.fixture()
        args[args.index("a,0,0,0")] = "a,-1e308,0,0"
        args[args.index("b,2,0,0")] = "b,1e308,0,0"
        args[args.index("fit,a,b,4")] = "fit,a,b,4"
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

        args = self.fixture()
        args[args.index("f,22.4,0,0")] = "f,1e308,0,0"
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("check output must be finite", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
