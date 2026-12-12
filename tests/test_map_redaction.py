"""Person blur for `ordo map` colours: unit seams and an end-to-end map run."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ordo.map_redaction import PersonMasker, blur_masked, detector_person_masker
from ordo.mapping import MapOptions, map_capture
from ordo.objects import Detection, DetectorInfo

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
IDENTITY_ROW = "0,0,0,0,0,0,1"


def _checkerboard(height: int, width: int) -> NDArray[np.uint8]:
    board = (np.indices((height, width)).sum(axis=0) % 2 * 255).astype(np.uint8)
    return np.repeat(board[..., None], 3, axis=2)


class FakeDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections

    def describe(self) -> DetectorInfo:
        return DetectorInfo(
            name="fake", version="test", weights="none", weights_sha256="0" * 64,
            settings={},
        )  # fmt: skip

    def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
        return self.detections


class BlurMaskedTests(TestCase):
    def test_empty_mask_returns_an_unchanged_copy(self) -> None:
        rgb = _checkerboard(12, 16)
        out, count = blur_masked(rgb, np.zeros((24, 32), dtype=bool))
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(out, rgb)
        self.assertIsNot(out, rgb)

    def test_partly_covered_low_res_pixel_is_blurred(self) -> None:
        rgb = _checkerboard(12, 16)
        mask = np.zeros((24, 32), dtype=bool)
        mask[1, 1] = True  # one full-res pixel inside low-res pixel (0, 0)
        out, count = blur_masked(rgb, mask)
        self.assertEqual(count, 1)
        self.assertNotIn(int(out[0, 0, 0]), (0, 255))
        np.testing.assert_array_equal(out[1:], rgb[1:])

    def test_masked_region_loses_its_pattern(self) -> None:
        rgb = _checkerboard(12, 16)
        mask = np.zeros((12, 16), dtype=bool)
        mask[2:10, 4:12] = True
        out, _ = blur_masked(rgb, mask)
        self.assertLess(out[2:10, 4:12].std(), rgb[2:10, 4:12].std() / 4)


class DetectorMaskerTests(TestCase):
    def test_pads_person_boxes_and_ignores_other_labels_and_low_scores(self) -> None:
        detector = FakeDetector(
            [
                Detection(
                    label="person", score=0.5, box_px=(10, 10, 20, 20), mask=None
                ),
                Detection(label="person", score=0.05, box_px=(0, 0, 5, 5), mask=None),
                Detection(label="cup", score=0.9, box_px=(30, 30, 39, 39), mask=None),
            ]
        )
        masker = detector_person_masker(detector, min_score=0.1)
        mask = masker.mask(np.zeros((40, 40, 3), dtype=np.uint8))
        self.assertTrue(mask[9, 9] and mask[21, 21])  # 10% padding
        self.assertFalse(mask[2, 2])  # below min_score
        self.assertFalse(mask[35, 35])  # not a person
        self.assertIn("fake", masker.name)


def _write_capture(root: Path, frames: int) -> list[int]:
    """Identity-pose camera facing a two-depth step whose edge column moves."""
    (root / "depth").mkdir(parents=True)
    (root / "camera_matrix.csv").write_text("40,0,32\n0,40,24\n0,0,1\n")
    edges = [6 + (k * 7) % 20 for k in range(frames)]
    for k, edge in enumerate(edges):
        depth = np.full((24, 32), 2000, np.uint16)
        depth[:, edge:] = 1500
        Image.fromarray(depth).save(root / "depth" / f"{k:06d}.png")
    rows = [f"{100 + k / 15:.6f},{k:06d},0,0,0,0,0,0,1" for k in range(frames)]
    header = "timestamp, frame, x, y, z, qx, qy, qz, qw"
    (root / "odometry.csv").write_text(header + "\n" + "\n".join(rows) + "\n")
    # 64x48 video = 2x the depth raster; white where depth is 1.5 m.
    video = np.zeros((frames, 48, 64, 3), np.uint8)
    for k, edge in enumerate(edges):
        video[k, :, 2 * edge :] = 255
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "64x48", "-r", "15", "-i", "-", "-c:v", "mpeg4", "-q:v", "1",
            "-pix_fmt", "yuv420p", str(root / "rgb.mp4"),
        ],
        input=video.tobytes(),
        check=True,
    )  # fmt: skip
    return edges


def _read_ply(path: Path) -> NDArray[np.void]:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    types = {"float": "<f4", "uchar": "u1", "ushort": "<u2"}
    fields = [
        (line.split()[2], types[line.split()[1]])
        for line in raw[:end].decode().splitlines()
        if line.startswith("property ")
    ]
    return np.frombuffer(raw[end:], dtype=fields)


@skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
class MapPersonBlurTests(TestCase):
    def test_blur_changes_colours_only_and_is_reported(self) -> None:
        options = MapOptions(frame_stride=1, voxel_size_m=0.05, min_view_support=1)
        with TemporaryDirectory() as name:
            root = Path(name)
            _write_capture(root / "capture", frames=70)

            def everyone(image: NDArray[np.uint8]) -> NDArray[np.bool_]:
                return np.ones(image.shape[:2], dtype=bool)

            plain = map_capture(
                root / "capture", output=root / "plain", options=options
            )
            blurred = map_capture(
                root / "capture",
                output=root / "blurred",
                options=options,
                person_masker=PersonMasker(name="everyone", mask=everyone),
            )
            raw = _read_ply(root / "plain" / "cloud.ply")
            safe = _read_ply(root / "blurred" / "cloud.ply")
        pairing = json.loads(json.dumps(plain["pairing"]))
        self.assertEqual(pairing["status"], "verified_by_image_check")
        self.assertEqual(plain["privacy"], {"person_blur": "not requested"})
        privacy = json.loads(json.dumps(blurred["privacy"]))
        self.assertEqual(privacy["person_blur"], "applied")
        self.assertEqual(privacy["frames_with_people"], 70)
        for axis in ("x", "y", "z"):
            np.testing.assert_array_equal(raw[axis], safe[axis])
        # The step edge is pure black/white in the raw cloud; blurring the
        # whole frame softens the colours of the points next to it.
        raw_rgb = np.stack([raw["red"], raw["green"], raw["blue"]], axis=1)
        safe_rgb = np.stack([safe["red"], safe["green"], safe["blue"]], axis=1)
        self.assertFalse(np.array_equal(raw_rgb, safe_rgb))


if __name__ == "__main__":
    main()
