import math
import unittest

from scripts.revisit_check import Anchor, ObjectObservation, check_revisits


def b_point(a: tuple[float, float, float]) -> tuple[float, float, float]:
    # B -> A is +90 degrees about Z, translated by (2, -1, .5).
    return (a[1] + 1, -a[0] - 2, a[2] - 0.5)


def observation(state: str, point: tuple[float, float, float] | None, *, walk: str, frame: str) -> ObjectObservation:
    return ObjectObservation("chair", walk, frame, "chair-7", state, point)


class RevisitCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        points = ((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.),(1.,1.,1.),(2.,1.,0.),(2.,2.,1.))
        self.fit = tuple(Anchor(f"fit-{i}", p, b_point(p)) for i,p in enumerate(points[:4]))
        self.held = tuple(Anchor(f"held-{i}", p, b_point(p)) for i,p in enumerate(points[4:]))

    def check(self, a: ObjectObservation, b: ObjectObservation, **kwargs: object):
        return check_revisits(fit_anchors=self.fit, held_out_anchors=self.held, object_a=a, object_b=b, **kwargs)

    def test_kabsch_uses_every_fit_anchor_and_known_motion(self) -> None:
        a = observation("observed", (4.,2.,1.), walk="walk-a", frame="frame-17")
        moved = (4.2,2.,1.)
        b = observation("observed", (moved[1]+1,-moved[0]-2,moved[2]-.5), walk="walk-b", frame="frame-21")
        result = self.check(a,b)
        self.assertEqual(result.status,"pass")
        self.assertAlmostEqual(result.displacement_m[0],.2,places=8)
        self.assertAlmostEqual(result.displacement_norm_m,.2,places=8)
        self.assertEqual(len(result.held_out_residuals_m),len(self.held))
        self.assertLess(result.held_out_max_m,1e-9)
        self.assertEqual((a.source_capture_id,a.source_frame_id,b.source_capture_id,b.source_frame_id),
                         ("walk-a","frame-17","walk-b","frame-21"))

    def test_ill_conditioned_fit_is_rejected(self) -> None:
        fit = tuple(Anchor(str(i),(float(i),0.,0.),(float(i),0.,0.)) for i in range(3))
        with self.assertRaisesRegex(ValueError,"ill-conditioned"):
            check_revisits(fit_anchors=fit,held_out_anchors=self.held,
                object_a=observation("observed",(0.,0.,0.),walk="a",frame="1"),
                object_b=observation("observed",(0.,0.,0.),walk="b",frame="2"))

    def test_inconsistent_overdetermined_fit_is_rejected(self) -> None:
        inconsistent = self.fit[:-1] + (Anchor("bad-fit", (0.,0.,3.), b_point((0.,0.,3.2))),)
        with self.assertRaisesRegex(ValueError,"overdetermined fit is inconsistent"):
            check_revisits(fit_anchors=inconsistent,held_out_anchors=self.held,
                object_a=observation("observed",(0.,0.,0.),walk="a",frame="1"),
                object_b=observation("observed",(0.,0.,0.),walk="b",frame="2"))

    def test_heldout_failure_reports_residuals_without_object_displacement(self) -> None:
        bad=self.held[:-1]+(Anchor("bad",(3.,2.,1.),(3.,2.,2.)),)
        result=check_revisits(fit_anchors=self.fit,held_out_anchors=bad,
            object_a=observation("observed",(0.,0.,0.),walk="a",frame="1"),
            object_b=observation("observed",(1.,0.,0.),walk="b",frame="2"))
        self.assertEqual(result.status,"fail")
        self.assertIsNone(result.displacement_m)
        self.assertEqual(len(result.held_out_residuals_m),len(bad))

    def test_both_absence_and_unobserved_are_not_displacements(self) -> None:
        absent=self.check(observation("absent",None,walk="a",frame="1"),observation("absent",None,walk="b",frame="2"))
        unseen=self.check(observation("observed",(0.,0.,0.),walk="a",frame="1"),observation("unobserved",None,walk="b",frame="2"))
        self.assertEqual(absent.status,"inconclusive")
        self.assertEqual(unseen.status,"inconclusive")
        self.assertIsNone(absent.displacement_m)
        self.assertIsNone(unseen.displacement_m)

    def test_uncertainty_gate_withholds_small_motion(self) -> None:
        result=self.check(observation("observed",(0.,0.,0.),walk="a",frame="1"),
            observation("observed",b_point((.01,0.,0.)),walk="b",frame="2"))
        self.assertEqual(result.status,"inconclusive")

    def test_invalid_thresholds_and_object_anchor_exclusion(self) -> None:
        with self.assertRaisesRegex(ValueError,"finite positive"):
            self.check(observation("observed",(0.,0.,0.),walk="a",frame="1"),observation("observed",(0.,0.,0.),walk="b",frame="2"),minimum_detectable_m=math.inf)
        anchors=(Anchor("leak",self.fit[0].a_m,self.fit[0].b_m,"chair-7"),)+self.fit[1:]
        with self.assertRaisesRegex(ValueError,"object ID"):
            check_revisits(fit_anchors=anchors,held_out_anchors=self.held,
                object_a=observation("observed",(0.,0.,0.),walk="a",frame="1"),
                object_b=observation("observed",(0.,0.,0.),walk="b",frame="2"))

    def test_malformed_vector_and_missing_source_identity_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError,"source capture/frame"):
            self.check(observation("observed",(0.,0.,0.),walk="",frame="1"),observation("observed",(0.,0.,0.),walk="b",frame="2"))
        malformed=observation("observed",(float("nan"),0.,0.),walk="a",frame="1")
        with self.assertRaisesRegex(ValueError,"finite XYZ"):
            self.check(malformed,observation("observed",(0.,0.,0.),walk="b",frame="2"))


if __name__ == "__main__":
    unittest.main()
