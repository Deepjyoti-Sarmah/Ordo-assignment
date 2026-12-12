import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import cv2
import numpy as np
from numpy.typing import NDArray

from ordo.walk_frames import (
    check_stereo_split,
    extract_walk_frames,
    sample_times,
    split_views,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _texture(seed: int, height: int, width: int) -> NDArray[np.uint8]:
    """Blob texture with corners ORB can find; independent per seed."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(height // 8, width // 8, 3), dtype=np.uint8)
    return np.asarray(
        cv2.resize(noise, (width, height), interpolation=cv2.INTER_NEAREST), np.uint8
    )


def _stereo_pair(
    *, near_px: int, far_px: int, row_offset_px: int = 0
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Left/right views of two fronto-parallel planes at different depths.

    The top half is the far plane (disparity `far_px`), the bottom half the
    near plane (`near_px`); the right view sees each shifted left.
    """
    scene = _texture(3, 240, 400)
    left = scene[:, 40:360]
    right = np.empty_like(left)
    right[:120] = scene[:120, 40 + far_px : 360 + far_px]
    right[120:] = scene[120:, 40 + near_px : 360 + near_px]
    right = np.roll(right, -row_offset_px, axis=0)
    return left.copy(), right.copy()


class SplitTests(TestCase):
    def test_sbs_split_returns_left_then_right_halves(self) -> None:
        frame = np.zeros((4, 6, 3), np.uint8)
        frame[:, 3:] = 255
        left, right = split_views(frame, layout="sbs")
        self.assertEqual(left.shape, (4, 3, 3))
        self.assertTrue((left == 0).all() and (right == 255).all())

    def test_odd_width_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "odd"):
            split_views(np.zeros((4, 5, 3), np.uint8), layout="sbs")

    def test_mono_layout_is_one_view(self) -> None:
        self.assertEqual(
            len(split_views(np.zeros((4, 5, 3), np.uint8), layout="mono")), 1
        )


class StereoSplitCheckTests(TestCase):
    def test_true_pair_with_mount_offset_is_consistent(self) -> None:
        left, right = _stereo_pair(near_px=24, far_px=8, row_offset_px=5)
        check = check_stereo_split(left, right, frame_index=0)
        self.assertTrue(check.consistent)
        self.assertAlmostEqual(check.median_dy_px, 5.0, delta=1.0)
        self.assertGreater(check.positive_disparity_fraction, 0.9)
        self.assertGreater(check.disparity_iqr_px, 4.0)

    def test_halves_from_unrelated_views_are_not_consistent(self) -> None:
        check = check_stereo_split(
            _texture(1, 240, 320), _texture(2, 240, 320), frame_index=0
        )
        self.assertFalse(check.consistent)

    def test_exchanged_halves_report_negative_disparity(self) -> None:
        left, right = _stereo_pair(near_px=24, far_px=8)
        check = check_stereo_split(right, left, frame_index=0)
        self.assertLess(check.positive_disparity_fraction, 0.1)


class SampleTimesTests(TestCase):
    def test_thirty_fps_at_three_hz_takes_every_tenth_sample(self) -> None:
        pts = [i / 30 for i in range(95)]
        chosen = sample_times(pts, rate_hz=3.0)
        self.assertEqual([o for o, _ in chosen], list(range(0, 95, 10)))
        self.assertAlmostEqual(chosen[2][1], 2 / 3)

    def test_dropped_samples_take_the_next_one_without_repeats(self) -> None:
        pts = [0.0, 0.1, 0.9, 1.0, 1.1]
        self.assertEqual([o for o, _ in sample_times(pts, rate_hz=2.0)], [0, 2, 3])


@skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
class ExtractionTests(TestCase):
    def test_sbs_video_writes_named_halves_with_source_index_and_time(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            video = root / "sbs.mp4"
            frames: list[NDArray[np.uint8]] = []
            for i in range(30):
                frame = np.zeros((64, 128, 3), np.uint8)
                frame[:, :64] = (200, 0, 0)  # left half red
                frame[:, 64:] = (0, 0, 200)  # right half blue
                frame[0:8, i : i + 8] = 255
                frames.append(frame)
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "128x64", "-r", "10", "-i", "-", "-c:v", "libx264",
                    "-qp", "0", "-pix_fmt", "yuv444p", str(video),
                ],
                input=b"".join(f.tobytes() for f in frames),
                check=True,
            )  # fmt: skip
            walk = extract_walk_frames(
                video,
                layout="sbs",
                rate_hz=2.0,
                image_dirs={"left": root / "L", "right": root / "R"},
                check_every=100,
            )
            self.assertEqual(
                [f.frame_index for f in walk.frames], [0, 5, 10, 15, 20, 25]
            )
            self.assertAlmostEqual(walk.frames[1].timestamp_s, 0.5, places=3)
            self.assertEqual(walk.view_size_px, (64, 64))
            left = cv2.imread(str(root / "L" / "f000005.jpg"))
            right = cv2.imread(str(root / "R" / "f000005.jpg"))
            assert left is not None and right is not None
            self.assertGreater(int(left[32, 32, 2]), 150)  # BGR: red channel
            self.assertGreater(int(right[32, 32, 0]), 150)  # blue channel
