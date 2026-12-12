import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from ordo.fusion import VoxelAccumulator
from ordo.redaction import (
    PersonBox,
    PersonDetector,
    RedactionError,
    blur_people,
    person_mask,
)
from ordo.walk_cli import parse_known_length, parse_walks
from ordo.walk_outputs import OUTPUT_FILES, TrajectoryRow, write_map


def _cloud() -> VoxelAccumulator:
    acc = VoxelAccumulator(voxel_size_m=0.1)
    rng = np.random.default_rng(0)
    floor = np.column_stack(
        (rng.uniform(0, 3, 500), rng.uniform(0, 3, 500), np.zeros(500))
    )
    acc.add_frame(floor, rgb=np.full((500, 3), 120, np.uint8))
    return acc


def _write(root: Path, *, metric: bool) -> None:
    rows = [
        TrajectoryRow(
            walk="w", frame_id=i * 10, timestamp_s=i / 3, position=(i * 0.5, 1.0, 1.4)
        )
        for i in range(4)
    ]
    write_map(
        root,
        title="synthetic",
        metric=metric,
        cloud=_cloud().result(),
        cloud_comment="synthetic",
        trajectory=rows,
        ledger={"frames": []},
        report={"walk": "w"},
        plan_height_window=(-0.1, 1.8),
    )


class WriteMapTests(TestCase):
    def test_unknown_scale_labels_every_length_as_sfm_units(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            _write(root, metric=False)
            self.assertEqual(
                sorted(p.name for p in root.iterdir()), sorted(OUTPUT_FILES)
            )
            with (root / "trajectory.csv").open() as stream:
                header = next(csv.reader(stream))
            self.assertEqual(header[3:6], ["x_sfm", "y_sfm", "z_sfm"])
            scene = json.loads((root / "scene.json").read_text())
            self.assertNotIn("path_m", scene)
            self.assertEqual(len(scene["path_sfm"]), 4)
            self.assertEqual(scene["up_axis"], "z")
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["plan"]["pixel_size_units"], "sfm")
            header_text = (root / "cloud.ply").read_bytes().split(b"end_header")[0]
            self.assertIn(b"element vertex", header_text)

    def test_metric_scale_writes_metre_columns_and_viewer_path(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            _write(root, metric=True)
            with (root / "trajectory.csv").open() as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(
                rows[0][3:7], ["x_m", "y_m", "z_m", "height_above_plan_floor_m"]
            )
            self.assertEqual(rows[2][1], "10")
            self.assertAlmostEqual(float(rows[2][6]), 1.4)
            scene = json.loads((root / "scene.json").read_text())
            self.assertEqual(scene["path_m"][1], [0.5, 1.0, 1.4])


class CliParsingTests(TestCase):
    def test_walks_zip_in_order_and_mismatch_fails(self) -> None:
        walks = parse_walks([Path("a.mp4"), Path("b.mp4")], ["mono", "sbs"], ["a", "b"])
        self.assertEqual(
            [(w.name, w.layout) for w in walks], [("a", "mono"), ("b", "sbs")]
        )
        with self.assertRaises(ValueError):
            parse_walks([Path("a.mp4")], ["mono", "sbs"], ["a"])

    def test_known_length_needs_two_points_and_a_length(self) -> None:
        known = parse_known_length("0,0,0,3,4,0,2.5")
        self.assertEqual(known.end, (3.0, 4.0, 0.0))
        self.assertEqual(known.length_m, 2.5)
        with self.assertRaises(ValueError):
            parse_known_length("0,0,0,1")


class RedactionTests(TestCase):
    def test_blur_changes_only_the_box_and_destroys_detail(self) -> None:
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        box = PersonBox(x0=10, y0=10, x1=42, y1=50, score=0.9)
        out = blur_people(image, [box])
        mask = person_mask((64, 64), [box])
        self.assertTrue(np.array_equal(out[~mask], image[~mask]))
        inside = out[10:50, 10:42].astype(np.float64)
        self.assertLess(
            inside.std(), 0.5 * image[10:50, 10:42].astype(np.float64).std()
        )
        self.assertEqual(int(mask.sum()), 32 * 40)

    def test_detector_refuses_unverified_weights(self) -> None:
        with TemporaryDirectory() as name:
            weights = Path(name) / "fake.onnx"
            weights.write_bytes(b"not a model")
            with self.assertRaisesRegex(RedactionError, "SHA-256"):
                PersonDetector(weights)
