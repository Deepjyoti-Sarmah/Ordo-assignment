#!/usr/bin/env python3
"""Synthetic-only, metric revisit alignment and object-change check.

The rigid transform maps revisit B into A. Inputs are already-corresponded XYZ
points in metres; identities must include source capture, frame and object IDs.
No capture loading or accuracy claim is made here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

Vector = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Anchor:
    name: str
    a_m: Vector
    b_m: Vector
    object_id: str | None = None


@dataclass(frozen=True, slots=True)
class ObjectObservation:
    name: str
    source_capture_id: str
    source_frame_id: str
    object_id: str
    state: Literal["observed", "absent", "unobserved"]
    point_m: Vector | None = None


@dataclass(frozen=True, slots=True)
class CheckResult:
    status: Literal["pass", "fail", "inconclusive"]
    rotation_b_to_a: tuple[Vector, Vector, Vector] | None
    translation_b_to_a_m: Vector | None
    held_out_residuals_m: tuple[tuple[str, float], ...]
    held_out_rms_m: float | None
    held_out_max_m: float | None
    alignment_uncertainty_m: float | None
    displacement_m: Vector | None
    displacement_norm_m: float | None
    reason: str


def _point(value: object, label: str) -> Vector:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{label} must be a finite XYZ metric point")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError(f"{label} must be a finite XYZ metric point")
    return (float(value[0]), float(value[1]), float(value[2]))


def _norm(v: Vector) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cross(a: Vector, b: Vector) -> Vector:
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _basis(points: tuple[Vector, ...]) -> tuple[Vector, Vector, Vector]:
    origin = points[0]
    u = tuple(points[1][i] - origin[i] for i in range(3))
    v = tuple(points[2][i] - origin[i] for i in range(3))
    nu, nv = _norm(u), _norm(v)
    cross = _cross(u, v)
    area = _norm(cross)
    if nu == 0 or nv == 0 or area <= 1e-10 * nu * nv:
        raise ValueError("fit anchors are ill-conditioned: repeated or nearly collinear points")
    x = tuple(c / nu for c in u)
    z = tuple(c / area for c in cross)
    y = _cross(z, x)
    return (x, y, z)


def _fit(source: tuple[Vector, ...], target: tuple[Vector, ...]) -> tuple[tuple[Vector, Vector, Vector], Vector]:
    # Kabsch fit using every declared fit anchor; reject rank-deficient covariance.
    n = len(source)
    cs = tuple(sum(p[i] for p in source) / n for i in range(3))
    ct = tuple(sum(p[i] for p in target) / n for i in range(3))
    s = tuple(tuple(p[i] - cs[i] for i in range(3)) for p in source)
    t = tuple(tuple(p[i] - ct[i] for i in range(3)) for p in target)
    # SVD-free stable 3D orthogonal Procrustes via Jacobi eigensolver on H^T H,
    # followed by orthonormalized singular vectors. Fixed iteration bound.
    h = [[sum(s[k][i] * t[k][j] for k in range(n)) for j in range(3)] for i in range(3)]
    # A quaternion Davenport matrix: largest eigenvector gives optimal proper rotation.
    trace = sum(h[i][i] for i in range(3))
    qmat = [[0.0] * 4 for _ in range(4)]
    qmat[0][0] = trace
    qmat[0][1], qmat[1][0] = h[1][2]-h[2][1], h[1][2]-h[2][1]
    qmat[0][2], qmat[2][0] = h[2][0]-h[0][2], h[2][0]-h[0][2]
    qmat[0][3], qmat[3][0] = h[0][1]-h[1][0], h[0][1]-h[1][0]
    for i in range(3):
        qmat[i+1][i+1] = 2*h[i][i]-trace
    for i,j in ((0,1),(0,2),(1,2)):
        qmat[i+1][j+1] = qmat[j+1][i+1] = h[i][j]+h[j][i]
    q = [1.0, 0.0, 0.0, 0.0]
    for _ in range(100):
        nxt = [sum(qmat[i][j]*q[j] for j in range(4)) for i in range(4)]
        length = math.sqrt(sum(x*x for x in nxt))
        if length < 1e-15:
            raise ValueError("fit anchors are ill-conditioned")
        nxt = [x/length for x in nxt]
        if sum((nxt[i]-q[i])**2 for i in range(4)) < 1e-28 or sum((nxt[i]+q[i])**2 for i in range(4)) < 1e-28:
            q = nxt
            break
        q = nxt
    w,x,y,z = q
    r: tuple[Vector, Vector, Vector] = ((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
        (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
        (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))
    # Require spatial support in three dimensions, not just a line/plane ambiguity.
    det_cov = _dot(s[0], _cross(s[1], s[2])) if n == 3 else 0.0
    if n == 3:
        _basis(source)
        _basis(target)
    else:
        # centered point cloud must have meaningful spread along all axes
        gram = [[sum(row[i]*row[j] for row in s) for j in range(3)] for i in range(3)]
        minor = gram[0][0]*gram[1][1]-gram[0][1]**2
        det = (gram[0][0]*(gram[1][1]*gram[2][2]-gram[1][2]**2)
               -gram[0][1]*(gram[0][1]*gram[2][2]-gram[1][2]*gram[0][2])
               +gram[0][2]*(gram[0][1]*gram[1][2]-gram[1][1]*gram[0][2]))
        if minor <= 1e-20 or det <= 1e-12 * max(1.0, gram[0][0]*gram[1][1]*gram[2][2]):
            raise ValueError("fit anchors are ill-conditioned")
    del det_cov
    mapped = tuple(sum(r[i][j]*cs[j] for j in range(3)) for i in range(3))
    translation = tuple(ct[i]-mapped[i] for i in range(3))
    return r, translation


def _apply(r: tuple[Vector, Vector, Vector], t: Vector, p: Vector) -> Vector:
    return tuple(sum(r[i][j]*p[j] for j in range(3))+t[i] for i in range(3))


def check_revisits(*, fit_anchors: tuple[Anchor, ...], held_out_anchors: tuple[Anchor, ...],
                   object_a: ObjectObservation, object_b: ObjectObservation,
                   max_held_out_rms_m: float = 0.03, max_held_out_error_m: float = 0.05,
                   minimum_detectable_m: float = 0.08) -> CheckResult:
    """Fit B to A on all fit anchors; score disjoint held-outs before object assessment.

    Thresholds are finite positive metres and supplied before movement is evaluated.
    """
    thresholds = (max_held_out_rms_m, max_held_out_error_m, minimum_detectable_m)
    if any(isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x) or x <= 0 for x in thresholds):
        raise ValueError("all thresholds must be finite positive metres")
    if not isinstance(fit_anchors, tuple) or not isinstance(held_out_anchors, tuple):
        raise ValueError("anchor sets must be tuples")
    if len(fit_anchors) < 3 or len(held_out_anchors) < 3:
        raise ValueError("need at least three fit and three held-out anchors")
    for anchor in fit_anchors + held_out_anchors:
        if not isinstance(anchor, Anchor) or not anchor.name.strip():
            raise ValueError("anchors require nonempty names")
        _point(anchor.a_m, f"anchor {anchor.name} A")
        _point(anchor.b_m, f"anchor {anchor.name} B")
    if set(a.name for a in fit_anchors) & set(a.name for a in held_out_anchors):
        raise ValueError("fit and held-out anchor sets must be disjoint")
    if len(set(a.name for a in fit_anchors+held_out_anchors)) != len(fit_anchors+held_out_anchors):
        raise ValueError("anchor names must be unique")
    if any(a.object_id in (object_a.object_id, object_b.object_id) for a in fit_anchors+held_out_anchors):
        raise ValueError("evaluated object ID cannot be used as an anchor")
    bpoints = tuple(_point(a.b_m, a.name) for a in fit_anchors)
    apoints = tuple(_point(a.a_m, a.name) for a in fit_anchors)
    r,t = _fit(bpoints, apoints)
    fit_residuals = tuple(_norm(tuple(_apply(r,t,bpoints[k])[i]-apoints[k][i] for i in range(3))) for k in range(len(bpoints)))
    if max(fit_residuals) > max_held_out_error_m:
        raise ValueError("overdetermined fit is inconsistent with the frozen residual gate")
    residuals = tuple((a.name, _norm(tuple(_apply(r,t,_point(a.b_m,a.name))[i]-_point(a.a_m,a.name)[i] for i in range(3)))) for a in held_out_anchors)
    rms = math.sqrt(sum(e*e for _,e in residuals)/len(residuals))
    maximum = max(e for _,e in residuals)
    uncertainty = rms + maximum
    identity_ok = all(isinstance(o,ObjectObservation) and o.name.strip() and o.object_id.strip() and o.source_capture_id.strip() and o.source_frame_id.strip() for o in (object_a,object_b))
    if not identity_ok or object_a.name != object_b.name or object_a.object_id != object_b.object_id:
        raise ValueError("observations require matching object identity and source capture/frame IDs")
    if rms > max_held_out_rms_m or maximum > max_held_out_error_m:
        return CheckResult("fail",r,t,residuals,rms,maximum,uncertainty,None,None,"held-out alignment gate failed")
    if object_a.state not in ("observed","absent","unobserved") or object_b.state not in ("observed","absent","unobserved"):
        raise ValueError("invalid object observation state")
    if object_a.state != "observed" or object_b.state != "observed":
        if object_a.state == object_b.state == "absent":
            return CheckResult("inconclusive",r,t,residuals,rms,maximum,uncertainty,None,None,"object observed absent in both captures; no displacement assessed")
        return CheckResult("inconclusive",r,t,residuals,rms,maximum,uncertainty,None,None,"absence or unobserved state prevents displacement assessment")
    if object_a.point_m is None or object_b.point_m is None:
        raise ValueError("observed objects require metric points")
    pa,pb = _point(object_a.point_m,"object A"),_point(object_b.point_m,"object B")
    aligned = _apply(r,t,pb)
    displacement = tuple(aligned[i]-pa[i] for i in range(3))
    magnitude = _norm(displacement)
    status: Literal["pass","inconclusive"] = "pass" if magnitude > max(minimum_detectable_m,2*uncertainty) else "inconclusive"
    return CheckResult(status,r,t,residuals,rms,maximum,uncertainty,displacement,magnitude,
        "observed displacement exceeds uncertainty gate" if status == "pass" else "displacement not distinguishable from uncertainty")
