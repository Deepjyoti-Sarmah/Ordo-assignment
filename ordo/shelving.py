"""Shelving runs and the residual-duplicate audit for an object inventory.

Detectors slice continuous shelving into arbitrary "shelf section" boxes, so
one physical run of shelving arrives as several same-label instances. This
module owns the rule that joins them (``shelving_run_groups`` with
``RunTolerances``), the record a
joined run becomes (``ShelvingRun``), and the audit of same-class pairs that
remain closer than the association distance (``audit_duplicates``).

All boxes are world-frame axis-aligned ``(min, max)`` corners in one length
unit (metres, or SfM units for a scale-unknown walk) with +Y or +Z up. The
horizontal plane is the other two axes. Nothing here reads files.
"""

import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Protocol

import numpy as np

from ordo.capture import FrameId
from ordo.objects import ObjectInstance, PlacedInstance, Sighting, Vector3

type UpAxis = Literal["y", "z"]
type Bounds = tuple[Vector3, Vector3]
"""World AABB as (min corner, max corner), min <= max on every axis."""

STRUCTURAL_LABELS = frozenset({"shelf section", "shelf", "fridge/freezer", "fridge"})
SHELVING_GAP_M = 0.25
"""Nominal largest footprint gap (metres) between sections of one run."""
SHELVING_THICKNESS_M = 0.5
"""Nominal largest centroid offset (metres) from a run's centre line.

Added after the first real-walk result, where inflated section boxes chained
71 of 77 sections into one store-sized run (see docs/objects.md)."""
NOMINAL_CAMERA_HEIGHT_M = 1.4
"""Assumed median worn-camera height above the floor, for scale-unknown walks."""

# A footprint whose longer horizontal span is at least this multiple of the
# shorter one has a usable long axis. Square-ish footprints (short sections, or
# shelving at roughly 45 degrees, whose AABB is inflated to a square) do not:
# their orientation is ambiguous from an AABB, so the alignment guard skips them.
_ELONGATED_RATIO = 1.5
# Sections of one run stand on the same floor: their vertical extents must
# overlap by at least half the shorter one, which keeps stacked fixtures apart.
_MIN_VERTICAL_OVERLAP = 0.5


@dataclass(frozen=True, slots=True, kw_only=True)
class ShelvingRun:
    """One physical run of structural shelving joined from several instances.

    Unlike ``ObjectInstance`` it may hold several sightings from one frame:
    adjacent sections are routinely detected together. ``frame_ids`` lists
    each supporting frame once; ``sightings`` keeps every member sighting.
    ``sections`` (at least two, all with ``label``) are in input order.
    """

    label: str
    sections: tuple[ObjectInstance, ...]

    def __post_init__(self) -> None:
        if len(self.sections) < 2:
            raise ValueError("a shelving run needs at least two sections")
        labels = {section.label for section in self.sections}
        if labels != {self.label}:
            raise ValueError(f"shelving run {self.label!r} has sections {labels}")

    @property
    def sightings(self) -> tuple[Sighting, ...]:
        """Every member sighting, ordered by frame ID (stable within a frame)."""
        return tuple(
            sorted(
                (s for section in self.sections for s in section.sightings),
                key=lambda s: s.frame_id,
            )
        )

    @property
    def frame_ids(self) -> tuple[FrameId, ...]:
        return tuple(sorted({s.frame_id for s in self.sightings}))

    @property
    def aabb_m(self) -> Bounds:
        """Bounding union of the sections' boxes."""
        return union_bounds(section.aabb_m for section in self.sections)

    @property
    def centroid_m(self) -> Vector3:
        """Centre of the union box: the run's extent, not its sighting density."""
        low, high = self.aabb_m
        return (
            (low[0] + high[0]) / 2,
            (low[1] + high[1]) / 2,
            (low[2] + high[2]) / 2,
        )

    @property
    def spread_m(self) -> float:
        """Largest per-section localization spread (run length is not spread)."""
        return max(section.spread_m for section in self.sections)

    @property
    def confidence(self) -> float:
        return float(np.mean([s.score for s in self.sightings]))

    def best_sighting(self) -> Sighting:
        """Highest score, ties broken by larger mask and then frame ID."""
        return max(self.sightings, key=lambda s: (s.score, s.mask_area_px, s.frame_id))


type InventoryEntry = ObjectInstance | ShelvingRun
"""An inventory row: an associated instance or a merged shelving run."""


def union_bounds(boxes: Iterable[Bounds]) -> Bounds:
    """Smallest AABB containing every box; fails on an empty iterable."""
    lows, highs = zip(*boxes, strict=True)
    x0, y0, z0 = (min(values) for values in zip(*lows, strict=True))
    x1, y1, z1 = (max(values) for values in zip(*highs, strict=True))
    return (x0, y0, z0), (x1, y1, z1)


class BoxedInstance(Protocol):
    """What the run rule reads: a label, a world AABB and a robust centroid."""

    @property
    def label(self) -> str: ...

    @property
    def aabb_m(self) -> Bounds: ...

    @property
    def centroid_m(self) -> Vector3: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class RunTolerances:
    """Run-rule lengths in the boxes' unit; both finite and >= 0.

    ``max_gap``: largest footprint gap between two linked sections.
    ``max_thickness``: largest distance of any member centroid from the
    least-squares line through the run's centroids, in the floor plane.
    """

    max_gap: float
    max_thickness: float

    def __post_init__(self) -> None:
        for name in ("max_gap", "max_thickness"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")

    @classmethod
    def nominal(cls, *, units_per_metre: float = 1.0) -> "RunTolerances":
        """``SHELVING_GAP_M`` and ``SHELVING_THICKNESS_M`` at a given scale."""
        return cls(
            max_gap=SHELVING_GAP_M * units_per_metre,
            max_thickness=SHELVING_THICKNESS_M * units_per_metre,
        )


def shelving_run_groups(
    items: Sequence[BoxedInstance], *, up_axis: UpAxis, tolerances: RunTolerances
) -> list[tuple[int, ...]]:
    """Partition items into shelving runs; return groups of input indices.

    Two boxes may link when they share a structural label and:

    - their vertical extents overlap by at least half the shorter one;
    - their horizontal footprints overlap or the Euclidean gap between the two
      footprint rectangles is at most ``max_gap`` (any direction in the floor
      plane, so diagonal shelving merges like axis-aligned shelving);
    - for each box whose footprint is elongated, the offset between the two
      footprint centres runs along that box's long axis, or sideways by at
      most ``max_gap``. This keeps back-to-back faces apart.

    Links are taken in order of increasing horizontal centroid distance (ties
    by index). A link joins two runs only if every centroid of the joined run
    stays within ``max_thickness`` of the run's centre line: one run of
    shelving is straight, so parallel shelves across an aisle, or sections
    whose boxes are inflated by background points, do not chain into one.
    A collinear chain A-B-C is one run even if A and C are far apart.

    Every input index appears in exactly one group; non-structural labels are
    singletons. Groups are ordered by their smallest index, each ascending.
    """
    up = 2 if up_axis == "z" else 1
    plane = [axis for axis in range(3) if axis != up]
    centres = [(item.centroid_m[plane[0]], item.centroid_m[plane[1]]) for item in items]
    links = sorted(
        (math.dist(centres[i], centres[j]), i, j)
        for i, j in combinations(range(len(items)), 2)
        if items[i].label == items[j].label
        and items[i].label in STRUCTURAL_LABELS
        and _continues_run(
            items[i].aabb_m,
            items[j].aabb_m,
            up_axis=up_axis,
            max_gap=tolerances.max_gap,
        )
    )
    run_of = list(range(len(items)))
    members: dict[int, list[int]] = {i: [i] for i in range(len(items))}
    for _, i, j in links:
        first, second = sorted((run_of[i], run_of[j]))
        if first == second:
            continue
        joined = members[first] + members[second]
        if _thickness([centres[k] for k in joined]) > tolerances.max_thickness:
            continue
        for k in members.pop(second):
            run_of[k] = first
        members[first] = joined
    return [tuple(sorted(group)) for _, group in sorted(members.items())]


def merge_shelving_runs(
    instances: Sequence[ObjectInstance],
    *,
    up_axis: UpAxis,
    tolerances: RunTolerances,
) -> list[InventoryEntry]:
    """Join structural instances into ``ShelvingRun``s by ``shelving_run_groups``.

    Uses each instance's ``aabb_m`` and ``centroid_m``. Unjoined instances are
    returned as they are; the result is a new list ordered by each group's
    first input member.
    """
    groups = shelving_run_groups(instances, up_axis=up_axis, tolerances=tolerances)
    return [
        instances[group[0]]
        if len(group) == 1
        else ShelvingRun(
            label=instances[group[0]].label,
            sections=tuple(instances[i] for i in group),
        )
        for group in groups
    ]


def units_per_metre_from_camera_heights(
    camera_heights: Iterable[float],
    *,
    camera_height_m: float = NOMINAL_CAMERA_HEIGHT_M,
) -> float:
    """Nominal scale of a scale-unknown, floor-aligned walk.

    ``camera_heights`` are camera positions above the floor (up coordinate,
    floor at 0) in the walk's units. Assuming their median is
    ``camera_height_m`` metres gives a nominal scale, not a measured one.
    Fails if the median is not finite and positive.
    """
    median = statistics.median(camera_heights)
    if not math.isfinite(median) or median <= 0:
        raise ValueError(f"median camera height {median} is not positive")
    return median / camera_height_m


@dataclass(frozen=True, slots=True, kw_only=True)
class DuplicateAudit:
    same_class_pairs_below_merge_distance: int
    class_histogram: dict[str, int]
    """Instances per label, sorted by label."""


def audit_duplicates(
    instances: Sequence[PlacedInstance], *, merge_distance: float
) -> DuplicateAudit:
    """Count residual same-label pairs strictly within the association distance.

    Supply the final instances (one world frame) and the nonnegative merge
    distance in their length units. Counts unordered Euclidean centroid pairs,
    even if co-visible; proximity is not proof of a duplicate. Returns a fresh
    histogram and does not modify inputs.
    """
    by_class: dict[str, list[Vector3]] = {}
    for instance in instances:
        by_class.setdefault(instance.label, []).append(instance.centroid_m)
    return DuplicateAudit(
        same_class_pairs_below_merge_distance=sum(
            math.dist(first, second) < merge_distance
            for centroids in by_class.values()
            for first, second in combinations(centroids, 2)
        ),
        class_histogram={label: len(by_class[label]) for label in sorted(by_class)},
    )


def _thickness(points: Sequence[tuple[float, float]]) -> float:
    """Largest distance of a point from the points' least-squares line."""
    if len(points) < 3:
        return 0.0
    centred = np.asarray(points, dtype=np.float64)
    centred -= centred.mean(axis=0)
    normal = np.linalg.svd(centred)[2][1]
    return float(np.abs(centred @ normal).max())


def _continues_run(
    first: Bounds, second: Bounds, *, up_axis: UpAxis, max_gap: float
) -> bool:
    up = 2 if up_axis == "z" else 1
    u, v = (0, 1) if up_axis == "z" else (0, 2)
    (low_a, high_a), (low_b, high_b) = first, second
    overlap = min(high_a[up], high_b[up]) - max(low_a[up], low_b[up])
    shorter = min(high_a[up] - low_a[up], high_b[up] - low_b[up])
    if overlap < 0 or overlap < _MIN_VERTICAL_OVERLAP * shorter:
        return False
    gap_u = max(low_b[u] - high_a[u], low_a[u] - high_b[u], 0.0)
    gap_v = max(low_b[v] - high_a[v], low_a[v] - high_b[v], 0.0)
    if math.hypot(gap_u, gap_v) > max_gap:
        return False
    offset_u = (low_b[u] + high_b[u] - low_a[u] - high_a[u]) / 2
    offset_v = (low_b[v] + high_b[v] - low_a[v] - high_a[v]) / 2
    for low, high in (first, second):
        span_u, span_v = high[u] - low[u], high[v] - low[v]
        if span_u >= _ELONGATED_RATIO * span_v:
            along, across = offset_u, offset_v
        elif span_v >= _ELONGATED_RATIO * span_u:
            along, across = offset_v, offset_u
        else:
            continue
        if abs(across) > max(abs(along), max_gap):
            return False
    return True
