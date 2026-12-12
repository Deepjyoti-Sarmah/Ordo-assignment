import unittest

from scripts.geometry.dense_plane_fixture import make_fixture


class DensePlaneFixtureTests(unittest.TestCase):
    def test_calibration_alignment_units_pose_and_support_oracle(self) -> None:
        fixture = make_fixture()
        self.assertEqual((fixture.width, fixture.height), (4, 3))
        self.assertEqual(len(fixture.depth_m), len(fixture.rgb))
        self.assertEqual(fixture.depth_m[0], 2.0)
        self.assertEqual(fixture.depth_m[5], 0.0)
        self.assertFalse(fixture.supported[5])
        self.assertEqual(sum(fixture.supported), 11)
        self.assertEqual(fixture.camera_to_world[2][3], 0.0)
        self.assertEqual(fixture.floor_up, (0.0, 1.0, 0.0))
        self.assertEqual(fixture.rgb[3], (180, 0, 128))
        # Pinhole oracle: pixel (u=3,v=2), z=2 m => camera (1.5,1,2) m.
        x = (3 - fixture.cx) * fixture.depth_m[11] / fixture.fx
        y = (2 - fixture.cy) * fixture.depth_m[11] / fixture.fy
        self.assertEqual((x, y, fixture.depth_m[11]), (1.5, 1.0, 2.0))


if __name__ == "__main__":
    unittest.main()
