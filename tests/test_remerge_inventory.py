import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase

from scripts.remerge_inventory import RemergeError, main, remerge, scale_rule

type Json = dict[str, object]


def stored(
    identifier: str,
    label: str,
    low: tuple[float, float, float],
    high: tuple[float, float, float],
    frames: list[tuple[int, float]],
) -> Json:
    return {
        "id": identifier,
        "label": label,
        "position_m": [(a + b) / 2 for a, b in zip(low, high, strict=True)],
        "aabb_m": {"min_m": list(low), "max_m": list(high)},
        "views": len(frames),
        "confidence": 0.5,
        "localization_spread_m": 0.01,
        "support": "supported",
        "best_frame_id": frames[0][0],
        "thumbnail": f"crops/{identifier}.jpg",
        "thumbnail_sha256": identifier[0] * 64,
        "evidence": [
            {"frame_id": f, "score": s, "image": f"frames/frame-{f:06d}.jpg"}
            for f, s in frames
        ],
    }


def walk_inventory() -> Json:
    # SfM units, +Z up, cameras 0.7 units above the floor: gap = 0.125 units.
    return {
        "version": 1,
        "up_axis": "z",
        "units": "SfM units (scale unknown)",
        "capture": {"coordinate_frame": "floor-aligned output frame, +Z up, floor z = 0"},
        "path_m": [[0.0, 0.0, 0.6], [1.0, 0.0, 0.7], [2.0, 0.0, 0.8]],
        "objects": [
            # Diagonal sections 0.1 apart corner to corner; a third across an aisle.
            stored("shelf-section-01", "shelf section", (0, 0, 0), (1, 1, 0.7),
                   [(0, 0.4), (2, 0.6)]),
            stored("shelf-section-02", "shelf section", (1.07, 1.07, 0),
                   (2, 2, 0.7), [(2, 0.9), (4, 0.5)]),
            stored("shelf-section-03", "shelf section", (3, 0, 0), (4, 1, 0.7),
                   [(4, 0.5), (6, 0.5)]),
            stored("shopping-basket-01", "shopping basket", (0, 0, 0),
                   (0.2, 0.2, 0.2), [(0, 0.8), (2, 0.8)]),
        ],
        "inventory": {"thresholds": {"merge_distance": 0.25}},
    }  # fmt: skip


class RemergeTests(TestCase):
    def test_joins_sections_keeps_evidence_paths_and_audits(self) -> None:
        inventory = walk_inventory()
        rule = scale_rule(inventory, camera_heights=None, up_axis="z")
        self.assertAlmostEqual(rule.units_per_metre, 0.5)
        self.assertAlmostEqual(rule.tolerances.max_gap, 0.125)
        result, audit = remerge(inventory, rule=rule, evidence_root="/objects")
        rows = cast(list[Json], result["objects"])
        self.assertEqual(
            [(r["id"], r["source_ids"]) for r in rows],
            [
                ("shelf-section-01", ["shelf-section-01", "shelf-section-02"]),
                ("shelf-section-02", ["shelf-section-03"]),
                ("shopping-basket-01", ["shopping-basket-01"]),
            ],
        )
        run = rows[0]
        self.assertEqual(run["views"], 3)
        self.assertEqual(run["aabb_m"], {"min_m": [0, 0, 0], "max_m": [2, 2, 0.7]})
        self.assertEqual(run["position_m"], [1.0, 1.0, 0.35])
        self.assertEqual(
            [e["frame_id"] for e in cast(list[Json], run["evidence"])], [0, 2, 2, 4]
        )
        # Best evidence (0.9) belongs to section 02, so its thumbnail is kept.
        self.assertEqual(
            (run["best_frame_id"], run["thumbnail"]),
            (2, "crops/shelf-section-02.jpg"),
        )
        self.assertEqual(
            audit["before"],
            {
                "same_class_pairs_below_merge_distance": 0,
                "class_histogram": {"shelf section": 3, "shopping basket": 1},
            },
        )
        after = cast(Json, audit["after"])
        self.assertEqual(
            after["class_histogram"], {"shelf section": 2, "shopping basket": 1}
        )
        meta = cast(Json, result["inventory"])
        self.assertEqual(
            cast(Json, meta["shelving_remerge"])["evidence_root"], "/objects"
        )
        # The source inventory is not modified.
        self.assertEqual(len(cast(list[object], inventory["objects"])), 4)

    def test_cli_writes_outputs_and_refuses_unaligned_scale_unknown_input(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "objects" / "inventory.json"
            source.parent.mkdir()
            source.write_text(json.dumps(walk_inventory()), encoding="utf-8")
            trajectory = root / "trajectory.csv"
            trajectory.write_text("frame_id,z_sfm\n0,1.4\n1,1.4\n", encoding="utf-8")
            output = root / "out"
            main(
                [str(source), "--output", str(output), "--trajectory", str(trajectory)]
            )
            audit = json.loads((output / "duplicate_audit.json").read_text())
            self.assertAlmostEqual(audit["max_gap"], 0.25)
            self.assertEqual(audit["evidence_root"], str(source.parent.resolve()))
            self.assertTrue((output / "inventory.json").is_file())
            with self.assertRaises(SystemExit):
                main([str(source), "--output", str(output)])
        unaligned = walk_inventory()
        unaligned["capture"] = {"coordinate_frame": "SfM model frame"}
        with self.assertRaisesRegex(RemergeError, "not floor-aligned"):
            scale_rule(unaligned, camera_heights=None, up_axis="z")
