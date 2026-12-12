"""Synthetic checks for the scale-prior estimates and their consensus.

Every scene is built in metres and divided by a known scale of 2.0 metres per
SfM unit; each metric range is centred (in log) on the true metric value, so
a correct estimator must return 2.0 m/unit.
"""

import math
import unittest

import numpy as np
from numpy.typing import NDArray

from scripts.benchmark import scale_priors as sp

SCALE = 2.0  # metres per SfM unit


def centred(value_m: float, *, factor: float = 1.2) -> sp.MetricRange:
    return sp.MetricRange(value_m / factor, value_m * factor, "m", "synthetic")


def estimate(measurement: sp.Measurement, metric: sp.MetricRange) -> sp.PriorEstimate:
    return sp.PriorEstimate("camera_height", "synthetic", measurement, metric, True, "")


def fixed(name: str, metres_per_unit: float, log_sigma: float) -> sp.PriorEstimate:
    """An estimate whose implied scale and total sigma are exactly as given."""
    metric = sp.MetricRange(
        math.exp(-sp.Z95 * log_sigma), math.exp(sp.Z95 * log_sigma), "m", "synthetic"
    )
    meas = sp.Measurement(1.0 / metres_per_unit, 0.0, 1, "synthetic")
    return sp.PriorEstimate("shelf_height", name, meas, metric, True, "")


def walk_line(
    speed_m_s: float, *, seconds: float = 60.0, height_m: float = 1.45
) -> NDArray[np.float64]:
    t = np.arange(0.0, seconds, 1.0 / 3.0)
    x = speed_m_s * t
    return np.column_stack([x, np.zeros_like(x), np.full_like(x, height_m)]) / SCALE


class KnownScaleTests(unittest.TestCase):
    def test_camera_height_recovers_scale(self) -> None:
        rng = np.random.default_rng(1)
        pos = walk_line(1.0)
        pos[:, 2] += rng.normal(0.0, 0.01, len(pos))
        meas = sp.camera_height(pos, floor_offset_sfm=0.0)
        self.assertAlmostEqual(meas.value_sfm, 1.45 / SCALE, delta=0.005)
        est = estimate(meas, centred(1.45))
        self.assertAlmostEqual(math.exp(est.log_scale), SCALE, delta=0.02)
        # The floor offset is a systematic sigma, not a correction.
        shifted = sp.camera_height(pos, floor_offset_sfm=0.0725)
        self.assertAlmostEqual(shifted.value_sfm, meas.value_sfm)
        self.assertGreater(shifted.log_sigma, 0.09)

    def test_walking_speed_recovers_scale(self) -> None:
        pos = walk_line(1.3)
        t = np.arange(len(pos)) / 3.0
        meas = sp.walking_speed(pos, t)
        self.assertAlmostEqual(meas.value_sfm, 1.3 / SCALE, places=9)
        self.assertAlmostEqual(math.exp(estimate(meas, centred(1.3)).log_scale), SCALE)

    def test_shelf_top_edge_recovers_scale_and_ignores_ceiling(self) -> None:
        rng = np.random.default_rng(2)
        shelves: list[sp.Footprint] = []
        parts: list[NDArray[np.float64]] = []
        for i in range(5):
            x0 = 2.0 * i
            n = 4000
            face = np.column_stack(
                [
                    rng.uniform(x0, x0 + 1.0, n),
                    rng.uniform(0.0, 0.5, n),
                    rng.uniform(0.0, 2.0, n),  # shelf 2.0 m tall
                ]
            )
            ceiling = np.column_stack(
                [
                    rng.uniform(x0, x0 + 1.0, 40),
                    rng.uniform(0.0, 0.5, 40),
                    np.full(40, 3.5),
                ]
            )
            parts += [face, ceiling]
            shelves.append(sp.Footprint(f"s{i}", (x0, 0.0, 0.0), (x0 + 1.0, 0.5, 2.0)))
        cloud = np.vstack(parts) / SCALE
        scaled = [
            sp.Footprint(
                s.object_id,
                (s.min_xyz[0] / SCALE, s.min_xyz[1] / SCALE, 0.0),
                (s.max_xyz[0] / SCALE, s.max_xyz[1] / SCALE, 1.0),
            )
            for s in shelves
        ]
        meas = sp.shelf_height(cloud, scaled, floor_offset_sfm=0.0)
        self.assertAlmostEqual(meas.value_sfm, 2.0 / SCALE, delta=0.03)
        self.assertAlmostEqual(
            math.exp(estimate(meas, centred(2.0)).log_scale), SCALE, delta=0.06
        )

    def test_aisle_width_recovers_scale(self) -> None:
        rng = np.random.default_rng(3)
        n = 20000
        x = rng.uniform(-5.0, 85.0, 2 * n)
        y = np.concatenate([np.full(n, 0.9), np.full(n, -0.9)])  # 1.8 m aisle
        z = rng.uniform(0.0, 2.0, 2 * n)
        cloud = np.column_stack([x, y, z]) / SCALE
        meas = sp.aisle_width(cloud, walk_line(1.3))
        self.assertAlmostEqual(meas.value_sfm, 1.8 / SCALE, places=6)
        self.assertAlmostEqual(math.exp(estimate(meas, centred(1.8)).log_scale), SCALE)

    def test_rig_baseline_recovers_scale(self) -> None:
        left = walk_line(1.0)[:50]
        right = left + np.array([0.1 / SCALE, 0.0, 0.0])
        free = sp.UnconstrainedBaseline(
            median_sfm=0.1 / SCALE, relative_mad=0.0, frames=50
        )
        meas = sp.rig_baseline(left, right, unconstrained=free)
        self.assertAlmostEqual(meas.value_sfm, 0.05)
        self.assertAlmostEqual(meas.log_sigma, 0.0)
        self.assertAlmostEqual(math.exp(estimate(meas, centred(0.1)).log_scale), SCALE)
        drifted = sp.UnconstrainedBaseline(
            median_sfm=0.055, relative_mad=0.1, frames=100
        )
        noisy = sp.rig_baseline(left, right, unconstrained=drifted)
        self.assertAlmostEqual(
            noisy.log_sigma, math.hypot(math.log(1.1), 0.1 / math.sqrt(10.0)), places=9
        )


class ConsensusMathTests(unittest.TestCase):
    def test_metric_range_is_a_95_percent_log_normal_interval(self) -> None:
        r = sp.MetricRange(1.0, math.exp(2 * sp.Z95), "m", "synthetic")
        self.assertAlmostEqual(r.log_sigma, 1.0)
        self.assertAlmostEqual(r.log_centre, sp.Z95)
        with self.assertRaises(ValueError):
            sp.MetricRange(2.0, 1.0, "m", "reversed")

    def test_inverse_variance_mean_and_chi2(self) -> None:
        c = sp.combine_log_estimates([0.0, 0.2], [0.1, 0.1])
        self.assertAlmostEqual(c.log_scale, 0.1)
        self.assertAlmostEqual(c.log_sigma, 0.1 / math.sqrt(2.0))
        self.assertAlmostEqual(c.chi2, 2.0)
        self.assertEqual(c.dof, 1)
        weighted = sp.combine_log_estimates([0.0, 1.0], [0.1, 0.2])
        self.assertAlmostEqual(weighted.log_scale, 0.2)  # weights 100 : 25

    def test_consensus_drops_outlier_and_keeps_agreeing_priors(self) -> None:
        ests = [fixed("a", 2.0, 0.1), fixed("b", 2.1, 0.1), fixed("c", 1.9, 0.1)]
        ests.append(fixed("far", 4.0, 0.1))
        result = sp.consensus(ests)
        self.assertEqual(result.outliers, ("shelf_height:far",))
        self.assertAlmostEqual(math.exp(result.kept.log_scale), 2.0, delta=0.01)
        self.assertGreater(result.kept.p_value, 0.5)
        self.assertLess(result.all_priors.p_value, 1e-6)
        pulls = dict(result.pulls)
        self.assertGreater(pulls["shelf_height:far"], 2.0)

    def test_consensus_inflates_sigma_by_birge_ratio_when_overdispersed(self) -> None:
        ests = [fixed("a", 2.0, 0.01), fixed("b", 2.04, 0.01)]
        result = sp.consensus(ests)
        self.assertEqual(result.outliers, ())  # never drops below two priors
        self.assertGreater(result.kept.birge_ratio, 1.0)
        self.assertAlmostEqual(
            result.log_sigma, result.kept.log_sigma * result.kept.birge_ratio
        )

    def test_excluded_priors_do_not_enter_consensus(self) -> None:
        diag = fixed("diag", 10.0, 0.01)
        diag = sp.PriorEstimate(
            diag.kind, diag.walk, diag.measurement, diag.metric, False, "diagnostic"
        )
        result = sp.consensus([fixed("a", 2.0, 0.1), fixed("b", 2.0, 0.1), diag])
        self.assertAlmostEqual(math.exp(result.kept.log_scale), 2.0)
        self.assertEqual(len(result.pulls), 2)

    def test_pooling_walks_does_not_shrink_the_shared_assumption(self) -> None:
        metric = centred(1.45)
        ests = [
            estimate(sp.Measurement(v, 0.01, 100, "synthetic"), metric)
            for v in (0.70, 0.72, 0.74)
        ]
        pooled = sp.pool_walks(ests)
        self.assertGreaterEqual(pooled.log_sigma, metric.log_sigma)
        self.assertAlmostEqual(pooled.measurement.value_sfm, 0.72, delta=0.001)
        with self.assertRaises(ValueError):
            sp.pool_walks([ests[0], fixed("x", 2.0, 0.1)])


if __name__ == "__main__":
    unittest.main()
