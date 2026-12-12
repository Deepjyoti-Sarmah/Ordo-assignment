import csv
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
from numpy.testing import assert_allclose
from PIL import Image

from ordo.capture import CameraIntrinsics, index_capture, read_observation
from ordo.lamar import (
    ConvertOptions,
    LamarError,
    RigidTransform,
    assign_depth,
    convert_session,
    gravity_up_alignment,
    nearest_within,
    read_session,
    reproject_range_to_camera,
    sensor_to_world,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
C45 = math.sqrt(0.5)
# Camera 16x12 px; depth sensor 4x2 px. Timestamps are microseconds.
SENSORS = "# sensor_id, name, sensor_type, [sensor_params]+\ncam, Grey, camera, PINHOLE, 16, 12, 10, 10, 8, 6\n"
# rig_from_cam: +90° about z, then +0.1 m along rig x. rig_from_depth: identity.
RIGS = f"# camera-to-rig\nrig, cam, {C45}, 0, 0, {C45}, 0.1, 0, 0\nrig, depth, 1, 0, 0, 0, 0, 0, 0\n"
# world_from_rig: identity rotation, translation (1, 2, 3); t=2000 is absent.
TRAJECTORIES = (
    "# camera-to-world\n"
    "1000, rig, 1, 0, 0, 0, 1, 2, 3\n"
    "1010, rig, 1, 0, 0, 0, 1, 2, 3\n"
    "3000, rig, 1, 0, 0, 0, 1, 2, 4\n"
)
IMAGES = "1000, cam, images/cam/1000.jpg\n2000, cam, images/cam/2000.jpg\n3000, cam, images/cam/3000.jpg\n"
DEPTHS = "1010, depth, depths/1010.png\n"
GRAVITY = "# down-in-keyframe\n1000, rig, 1, 0, 0\n3000, rig, 1, 0, 0\n"
IMU = "1000, accel_sensor, 9.8, 0, 0\n1500, gyro_sensor, 0.1, 0.2, 0.3\n9000, accel_sensor, 1, 1, 1\n"


def write_session(root: Path) -> Path:
    session = root / "hl_test"
    (session / "raw_data" / "images" / "cam").mkdir(parents=True)
    (session / "raw_data" / "depths").mkdir(parents=True)
    for name, text in {
        "sensors.txt": SENSORS,
        "rigs.txt": RIGS,
        "trajectories.txt": TRAJECTORIES,
        "images.txt": IMAGES,
        "depths.txt": DEPTHS,
        "gravity.txt": GRAVITY,
        "imu.txt": IMU,
    }.items():
        (session / name).write_text(text, encoding="utf-8")
    for stamp in (1000, 2000, 3000):
        pixels = np.full((12, 16), stamp // 20, dtype=np.uint8)
        Image.fromarray(pixels).save(session / "raw_data/images/cam" / f"{stamp}.jpg")
    # Every depth ray points along the sensor's +Z at 2.5 m ray length, except
    # column 1 whose ray is (0, 0.2, 1): 2.5 m along it has z = 2.5/√1.04 m.
    lut = np.zeros((2, 4, 2))
    lut[:, 1, 1] = 0.2
    np.save(session / "depth_LUT.npy", lut)
    rng = np.full((2, 4), 2500, dtype=np.uint16)
    Image.fromarray(rng).save(session / "raw_data/depths/1010.png")
    return session


class GeometryTests(TestCase):
    def test_camera_to_world_composes_rig_pose_with_extrinsic(self) -> None:
        with TemporaryDirectory() as tmp:
            session = read_session(write_session(Path(tmp)))
        pose = sensor_to_world(session, "cam", 1000)
        assert pose is not None
        # Camera +X → rig +Y (90° about z); origin at rig (0.1, 0, 0) → world (1.1, 2, 3).
        assert_allclose(pose.translation_m, [1.1, 2.0, 3.0], atol=1e-12)
        assert_allclose(
            pose.apply(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])),
            [[1.1, 3.0, 3.0], [1.1, 2.0, 5.0]],
            atol=1e-12,
        )
        self.assertIsNone(sensor_to_world(session, "cam", 2000))

    def test_quaternion_round_trip(self) -> None:
        pose = RigidTransform.from_quaternion(C45, 0, 0, C45, translation_m=(0, 0, 0))
        assert_allclose(pose.quaternion_xyzw(), (0, 0, C45, C45), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "unit quaternion"):
            RigidTransform.from_quaternion(2, 0, 0, 0, translation_m=(0, 0, 0))

    def test_range_is_converted_to_camera_z_in_millimetres(self) -> None:
        lut = np.zeros((1, 2, 2))
        lut[0, 1, 0] = 0.75
        depth = reproject_range_to_camera(
            np.array([[2000, 2500]], dtype=np.uint16),
            lut,
            camera_from_depth=RigidTransform.of(np.eye(3), np.zeros(3)),
            intrinsics=CameraIntrinsics(fx=4, fy=4, cx=2, cy=1),
            raster_size=(6, 3),
        )
        self.assertEqual(depth.dtype, np.uint16)
        # Ray (0,0,1) at 2.0 m → z 2000 mm at (cx, cy); ray (0.75,0,1) at
        # 2.5 m → (1.5, 0, 2.0) m → u = 4·0.75 + 2 = 5, z 2000 mm.
        expected = np.zeros((3, 6), dtype=np.uint16)
        expected[1, 2] = 2000
        expected[1, 5] = 2000
        assert_allclose(depth, expected)

    def test_nearest_surface_wins_and_translation_moves_depth(self) -> None:
        lut = np.zeros((1, 2, 2))
        depth = reproject_range_to_camera(
            np.array([[3000, 1000]], dtype=np.uint16),
            lut,
            camera_from_depth=RigidTransform.of(np.eye(3), np.array([0.0, 0.0, 0.5])),
            intrinsics=CameraIntrinsics(fx=1, fy=1, cx=0, cy=0),
            raster_size=(1, 1),
        )
        self.assertEqual(int(depth[0, 0]), 1500)

    def test_timestamp_association(self) -> None:
        times = [100, 300]
        self.assertEqual(nearest_within(times, 190, max_dt_us=100), 0)
        self.assertEqual(nearest_within(times, 200, max_dt_us=100), 0)
        self.assertEqual(nearest_within(times, 290, max_dt_us=100), 1)
        self.assertIsNone(nearest_within(times, 500, max_dt_us=100))
        self.assertIsNone(nearest_within([], 1, max_dt_us=100))
        # Depth 140 and 160 both pick camera 100 (Δ 40, 60) → 140 wins; 160
        # is unused rather than reused. Depth 330 → camera 300. 900 is too far.
        self.assertEqual(
            assign_depth([100, 300, 500], [140, 160, 330, 900], max_dt_us=100),
            {0: 0, 1: 2},
        )

    def test_gravity_alignment_maps_down_to_minus_y(self) -> None:
        with TemporaryDirectory() as tmp:
            session = read_session(write_session(Path(tmp)))
        alignment = gravity_up_alignment(session)
        assert alignment is not None
        rotation, spread_deg, samples = alignment
        assert_allclose(rotation.rotation @ [1.0, 0.0, 0.0], [0, -1, 0], atol=1e-12)
        self.assertEqual(samples, 2)
        self.assertAlmostEqual(spread_deg, 0.0, places=6)

    def test_keeps_only_the_largest_sub_map_component(self) -> None:
        with TemporaryDirectory() as tmp:
            root = write_session(Path(tmp))
            (root / "components.txt").write_text(
                "# timestamp_us, rig, cc_idx\n1000, rig, 0\n1010, rig, 0\n3000, rig, 1\n"
            )
            session = read_session(root)
        self.assertEqual(session.kept_component, 0)
        self.assertEqual(dict(session.component_sizes), {0: 2, 1: 1})
        self.assertEqual(session.poses_in_other_components, frozenset({3000}))
        self.assertIsNone(sensor_to_world(session, "cam", 3000))
        self.assertEqual(sorted(session.down_in_rig), [1000])

    def test_rejects_non_pinhole_camera(self) -> None:
        with TemporaryDirectory() as tmp:
            session = write_session(Path(tmp))
            (session / "sensors.txt").write_text(
                "cam, Grey, camera, OPENCV, 16, 12, 10, 10, 8, 6, 0.1, 0, 0, 0\n"
            )
            with self.assertRaisesRegex(LamarError, "sensors.txt:1"):
                read_session(session)


@skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
class ConvertTests(TestCase):
    def test_converts_to_stray_layout_without_guessing_poses(self) -> None:
        with TemporaryDirectory() as tmp:
            session = write_session(Path(tmp))
            out = Path(tmp) / "out"
            provenance = convert_session(
                session,
                out,
                options=ConvertOptions(gravity_align=False, max_depth_dt_ms=1.0),
            )
            self.assertEqual(provenance["license"], "CC BY-SA 4.0")
            self.assertEqual(provenance["session_id"], "hl_test")
            size = json.loads((out / "calibration_size.json").read_text())
            self.assertEqual(size, {"width": 16, "height": 12})
            with (out / "frames.csv").open(newline="") as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual([f["pose"] for f in frames][1][:7], "missing")
            self.assertEqual(frames[0]["depth_timestamp_us"], "1010")
            index = index_capture(out)
            self.assertEqual(sorted(index.track.poses), ["000000", "000002"])
            self.assertEqual(sorted(index.depth_paths), ["000000"])
            pose = index.track.poses["000002"].camera_to_world
            assert_allclose(pose.translation_m, [1.1, 2.0, 4.0], atol=1e-9)
            assert_allclose(pose.rotation[1], [1.0, 0.0, 0.0], atol=1e-9)
            observation = read_observation(index, "000000", image_size=(16, 12))
            # Camera = Rz(90°) about the depth sensor's z, 0.1 m along rig x,
            # so camera coords are (y, 0.1 - x, z). Depth raster 8x6 has
            # fx = fy = 5, cx = 4, cy = 3. Axial ray (0, 0, 2.5) → (0, 0.1, 2.5)
            # → (u, v) = (4, 3.2). Ray (0, 0.2, 1)·2.5/√1.04 = (0, 0.4903, 2.4515)
            # → (0.4903, 0.1, 2.4515) → (5, 3.2), z 2451 mm. Both rays repeat
            # over the two LUT rows and land on the same pixel.
            expected = np.zeros((6, 8))
            expected[3, 4] = 2.5
            expected[3, 5] = 2.451
            assert_allclose(observation.depth_m, expected, atol=1e-9)
            with (out / "imu.csv").open(newline="") as stream:
                imu = list(csv.reader(stream))
            self.assertEqual(imu[1], ["0.001000", "9.8", "0", "0", "0.1", "0.2", "0.3"])
            self.assertEqual(len(imu), 2)
            stored = json.loads((out / "provenance.json").read_text())
            self.assertEqual(stored["counts"]["missing_pose"], 1)
            with self.assertRaisesRegex(LamarError, "already contains"):
                convert_session(session, out, options=ConvertOptions())

    def test_skips_gravity_alignment_when_estimates_disagree(self) -> None:
        with TemporaryDirectory() as tmp:
            session = write_session(Path(tmp))
            # Down at t=3000 is 90° from down at t=1000 under the same rotation.
            (session / "gravity.txt").write_text(
                "1000, rig, 1, 0, 0\n3000, rig, 0, 1, 0\n"
            )
            out = Path(tmp) / "out"
            convert_session(session, out, options=ConvertOptions())
            stored = json.loads((out / "provenance.json").read_text())
            self.assertIn("not applied", stored["world"]["gravity_alignment"])
            pose = index_capture(out).track.poses["000002"].camera_to_world
            assert_allclose(pose.translation_m, [1.1, 2.0, 4.0], atol=1e-9)
