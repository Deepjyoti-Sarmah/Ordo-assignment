import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase

import numpy as np
from jsonschema import Draft202012Validator
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from PIL import Image

from dataset.scene import decode_json, load_scene
from ordo.capture import CameraIntrinsics, CameraToWorld, DepthObservation
from ordo.inventory import (
    InventoryError,
    InventorySettings,
    RgbSample,
    build_inventory,
)
from ordo.objects import (
    BoxXYXY,
    Detection,
    DetectorInfo,
    Localization,
    QuarterTurns,
    Sighting,
    associate_sightings,
    detect_in_source_frame,
    localize_detection,
    rotate_box,
    suppress_same_object_duplicates,
    upright_quarter_turns,
)

# 180° about optical X: camera +Y (image down) is world -Y, so frames are upright.
UPRIGHT = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
SCHEMA = Path(__file__).parents[1] / "dataset/schema/scene-v1.schema.json"


def box_mask(shape: tuple[int, int], box: BoxXYXY) -> NDArray[np.bool_]:
    mask = np.zeros(shape, dtype=bool)
    left, top, right, bottom = (int(v) for v in box)
    mask[top:bottom, left:right] = True
    return mask


def detection(label: str, box: BoxXYXY, *, score: float = 0.9) -> Detection:
    return Detection(label=label, score=score, box_px=box, mask=box_mask((48, 64), box))


def sighting(
    frame_id: str, label: str, centroid: tuple[float, float, float]
) -> Sighting:
    return Sighting(
        frame_id=frame_id,
        label=label,
        score=0.8,
        box_px=(0.0, 0.0, 1.0, 1.0),
        mask_area_px=1,
        localization=Localization(
            centroid_m=centroid,
            aabb_min_m=centroid,
            aabb_max_m=centroid,
            point_count=50,
            median_depth_m=2.0,
        ),
    )


class GeometryTests(TestCase):
    def test_contained_same_label_duplicate_is_suppressed_but_neighbours_kept(
        self,
    ) -> None:
        union = detection("chair", (10, 10, 50, 40), score=0.6)
        inner = detection("chair", (10, 10, 30, 40), score=0.9)
        neighbour = detection("chair", (30, 10, 50, 40), score=0.5)
        cup = detection("cup", (12, 12, 20, 20), score=0.4)
        kept = suppress_same_object_duplicates([union, inner, cup])
        self.assertEqual(
            [(d.label, d.score) for d in kept], [("chair", 0.9), ("cup", 0.4)]
        )
        kept = suppress_same_object_duplicates([inner, neighbour])
        self.assertEqual(len(kept), 2)

    def test_rotate_box_matches_numpy_rot90(self) -> None:
        source = box_mask((48, 64), (5, 10, 20, 14))
        for turns in cast(tuple[QuarterTurns, ...], (0, 1, 2, 3)):
            rotated = np.rot90(source, turns)
            rows, cols = np.nonzero(rotated)
            expected = (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
            self.assertEqual(
                rotate_box((5, 10, 20, 14), turns, size_wh=(64, 48)), expected
            )

    def test_upright_turns_follow_gravity(self) -> None:
        def turns(rotation: tuple[tuple[float, float, float], ...]) -> int:
            pose = CameraToWorld(rotation=rotation, translation_m=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
            return upright_quarter_turns(pose)

        self.assertEqual(turns(UPRIGHT), 0)
        self.assertEqual(turns(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))), 2)
        # Camera -X (image left) is world +Y: rotate clockwise (k=3).
        self.assertEqual(turns(((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))), 3)
        self.assertEqual(turns(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))), 1)

    def test_detections_come_back_in_source_pixels(self) -> None:
        class Fake:
            def describe(self) -> DetectorInfo:
                raise NotImplementedError

            def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
                # Detector sees the upright (64 wide -> 48 wide) image.
                assert image_rgb.shape[:2] == (64, 48)
                box = (2.0, 3.0, 10.0, 7.0)
                return [
                    Detection(
                        label="cup", score=0.9, box_px=box, mask=box_mask((64, 48), box)
                    )
                ]

        image = np.zeros((48, 64, 3), dtype=np.uint8)
        [found] = detect_in_source_frame(Fake(), image, 3)
        assert found.mask is not None
        rows, cols = np.nonzero(found.mask)
        self.assertEqual(
            found.box_px, (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
        )

    def test_localizes_mask_with_independently_computed_centroid(self) -> None:
        depth = np.full((24, 32), 2.0)
        depth[12, 14] = 5.0  # background inside the mask: rejected by the MAD band
        depth.setflags(write=False)
        observation = DepthObservation(
            frame_id="000000",
            depth_m=depth,
            intrinsics=CameraIntrinsics(fx=16.0, fy=16.0, cx=16.0, cy=12.0),
            camera_to_world=CameraToWorld(
                rotation=UPRIGHT, translation_m=(1.0, 1.5, 0.0)
            ),
        )
        located = localize_detection(
            detection("cup", (20, 16, 36, 32)),
            observation,
            rgb_size_wh=(64, 48),
            max_depth_m=6.0,
            min_points=20,
        )
        assert located is not None
        # RGB box -> depth u 10..17, v 8..15; eroded -> u 11..16, v 9..14 (36 px, 1 rejected).
        self.assertEqual(located.point_count, 35)
        # Per-axis median of the 35 kept pixels is the 18th: u = 13, v = 11.
        # x = (13 - 16) * 2 / 16, y = (11 - 12) * 2 / 16, z = 2; flip y/z, translate.
        assert_allclose(located.centroid_m, (0.625, 1.625, -2.0), atol=1e-9)
        self.assertEqual(located.median_depth_m, 2.0)

    def test_depthless_or_tiny_support_is_rejected(self) -> None:
        depth = np.zeros((24, 32))
        depth.setflags(write=False)
        observation = DepthObservation(
            frame_id="000000",
            depth_m=depth,
            intrinsics=CameraIntrinsics(fx=16.0, fy=16.0, cx=16.0, cy=12.0),
            camera_to_world=CameraToWorld(
                rotation=UPRIGHT, translation_m=(0.0, 0.0, 0.0)
            ),
        )
        for box in ((20, 16, 36, 32), (0, 0, 2, 2)):
            self.assertIsNone(
                localize_detection(
                    detection("cup", box),
                    observation,
                    rgb_size_wh=(64, 48),
                    max_depth_m=6.0,
                    min_points=20,
                )
            )


class AssociationTests(TestCase):
    def test_one_object_seen_in_many_frames_is_one_instance(self) -> None:
        jitter = [
            (0.0, 0.0, 0.0),
            (0.05, 0.0, 0.0),
            (0.0, 0.04, 0.0),
            (-0.03, 0.0, 0.02),
        ]
        found = associate_sightings(
            [sighting(f"{i:06d}", "cup", c) for i, c in enumerate(jitter)],
            merge_distance_m=0.3,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].frame_ids, ("000000", "000001", "000002", "000003"))

    def test_co_visible_neighbours_stay_separate(self) -> None:
        found = associate_sightings(
            [
                sighting("000000", "chair", (0.0, 0.0, 0.0)),
                sighting("000000", "chair", (0.3, 0.0, 0.0)),
                sighting("000005", "chair", (0.02, 0.0, 0.0)),
                sighting("000005", "chair", (0.31, 0.0, 0.0)),
            ],
            merge_distance_m=0.5,
        )
        self.assertEqual(len(found), 2)
        self.assertEqual({len(i.frame_ids) for i in found}, {2})
        assert_allclose(
            sorted(i.centroid_m[0] for i in found), [0.01, 0.305], atol=1e-9
        )

    def test_labels_and_distance_separate_instances(self) -> None:
        found = associate_sightings(
            [
                sighting("000000", "cup", (0.0, 0.0, 0.0)),
                sighting("000005", "bottle", (0.0, 0.0, 0.0)),
                sighting("000010", "cup", (2.0, 0.0, 0.0)),
            ],
            merge_distance_m=0.5,
        )
        self.assertEqual(sorted(i.label for i in found), ["bottle", "cup", "cup"])


class ScriptedDetector:
    def __init__(self, script: dict[int, list[Detection]]) -> None:
        self.script = script
        self.calls = 0

    def describe(self) -> DetectorInfo:
        return DetectorInfo(
            name="scripted fake",
            version="test",
            weights="none",
            weights_sha256="0" * 64,
            settings={"min_score": 0.1},
        )

    def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
        result = self.script.get(self.calls, [])
        self.calls += 1
        return result


class InventoryCommandTests(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.capture = self.root / "capture"
        (self.capture / "depth").mkdir(parents=True)
        # K is in the 64x48 video image domain (as `ordo map` assumes); it scales
        # to fx=16, cx=16, cy=12 on the 32x24 depth raster.
        (self.capture / "camera_matrix.csv").write_text("32,0,32\n0,32,24\n0,0,1\n")
        rows = ["timestamp, frame, x, y, z, qx, qy, qz, qw"]
        for i in range(11):
            rows.append(f"{100 + i / 15},{i:06d},1,1.5,0,1,0,0,0")
            Image.fromarray(np.full((24, 32), 2000, dtype=np.uint16)).save(
                self.capture / "depth" / f"{i:06d}.png"
            )
        (self.capture / "odometry.csv").write_text("\n".join(rows) + "\n")

    def samples(self) -> list[RgbSample]:
        # Every video sample k pairs with frame ID k; detection runs on 0, 5, 10.
        result: list[RgbSample] = []
        for index in range(11):
            image = np.full((48, 64, 3), 90, dtype=np.uint8)
            image[0:24, 40:64] = ((np.indices((24, 24)).sum(axis=0) % 2) * 255)[
                ..., None
            ]
            result.append(RgbSample(ordinal=index, pts_s=index / 15, image=image))
        return result

    def run_inventory(self, output: Path) -> None:
        cup = detection("cup", (20, 16, 36, 32))
        person = detection("person", (40, 0, 64, 24), score=0.3)
        books = [
            detection("book", (2, 30, 14, 46)),
            detection("book", (14, 30, 26, 46)),
        ]
        detector = ScriptedDetector(
            {
                0: [cup, detection("chair", (0, 0, 16, 16)), *books],
                1: [cup, person, *books],
                2: [cup],
            }
        )
        build_inventory(
            self.capture,
            output=output,
            samples=self.samples(),
            sample_count=11,
            detector=detector,
            settings=InventorySettings(stride=5, merge_distance_m=0.5),
        )

    def test_writes_schema_valid_deduplicated_inventory_with_redacted_evidence(
        self,
    ) -> None:
        output = self.root / "out"
        self.run_inventory(output)
        manifest = decode_json((output / "inventory.json").read_text(encoding="utf-8"))
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        assert isinstance(schema, dict)
        # jsonschema is untyped; the schema dict was just decoded and checked above.
        Draft202012Validator(cast(dict[str, object], schema)).validate(manifest)  # pyright: ignore[reportUnknownMemberType]
        scene = load_scene(output / "inventory.json")
        by_label = {o.label: o for o in scene.objects if o.label != "book"}
        self.assertEqual(
            sorted(o.label for o in scene.objects), ["book", "book", "cup"]
        )
        cup = by_label["cup"]
        self.assertEqual((cup.views, cup.support), (3, "supported"))
        self.assertEqual([e.frame_id for e in cup.evidence], [0, 5, 10])
        assert_allclose(cup.position_m, (0.6875, 1.5625, -2.0), atol=1e-4)
        assert cup.aabb_m is not None
        self.assertTrue(all(a <= b for a, b in zip(*cup.aabb_m, strict=True)))
        self.assertEqual(cup.evidence[1].timestamp_s, 100 + 5 / 15)
        self.assertEqual(cup.evidence[0].review, "pending_human_review")
        self.assertEqual(cup.evidence[0].bbox_px, (20.0, 16.0, 36.0, 32.0))

        assert isinstance(manifest, dict)
        inventory = cast(dict[str, object], manifest)["inventory"]
        assert isinstance(inventory, dict)
        inventory = cast(dict[str, object], inventory)
        self.assertEqual(
            cast(dict[str, object], inventory["pairing"])["status"], "assumed"
        )
        unsupported = cast(list[dict[str, object]], inventory["unsupported"])
        self.assertEqual([u["label"] for u in unsupported], ["chair"])
        duplicates = cast(list[dict[str, object]], inventory["suspected_duplicates"])
        self.assertEqual([d["co_visible"] for d in duplicates], [True])

        # Evidence digests match bytes; the person region of frame 5 is blurred.
        for evidence in cup.evidence:
            assert evidence.image is not None and evidence.sha256 is not None
            data = (output / evidence.image).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), evidence.sha256)
        with Image.open(
            io.BytesIO((output / "frames/frame-000005.jpg").read_bytes())
        ) as im:
            blurred = np.asarray(im.convert("L"), dtype=np.float64)[4:20, 44:60]
        with Image.open(
            io.BytesIO((output / "frames/frame-000000.jpg").read_bytes())
        ) as im:
            sharp = np.asarray(im.convert("L"), dtype=np.float64)[4:20, 44:60]
        self.assertLess(blurred.std(), sharp.std() / 4)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["frames"]["with_people_blurred"], 1)
        self.assertTrue((output / "context.ply").read_bytes().startswith(b"ply\n"))

    def test_context_cloud_colours_come_from_the_blurred_frame(self) -> None:
        # The person box covers the checkerboard (pure 0/255) in every detected
        # frame, so any unblurred colour in context.ply would be 0 or 255.
        person = detection("person", (40, 0, 64, 24), score=0.3)
        cup = detection("cup", (20, 16, 36, 32))
        output = self.root / "blurred-cloud"
        build_inventory(
            self.capture,
            output=output,
            samples=self.samples(),
            sample_count=11,
            detector=ScriptedDetector({i: [cup, person] for i in range(3)}),
            settings=InventorySettings(stride=5, merge_distance_m=0.5),
        )
        data = (output / "context.ply").read_bytes()
        body = data[data.index(b"end_header\n") + len(b"end_header\n") :]
        vertex = np.frombuffer(
            body,
            dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))],
        )
        self.assertGreater(len(vertex), 0)
        board = vertex["rgb"][(vertex["rgb"] != 90).any(axis=1)]
        self.assertGreater(len(board), 0)
        self.assertFalse(np.isin(board, (0, 255)).all(axis=1).any())

    def test_refuses_nonempty_output(self) -> None:
        output = self.root / "out"
        output.mkdir()
        (output / "keep.txt").write_text("x")
        with self.assertRaisesRegex(InventoryError, "not empty"):
            self.run_inventory(output)
