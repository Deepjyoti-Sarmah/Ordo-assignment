"""Independent deterministic analytic RGB-D plane fixture for geometry verification.

Coordinates: camera x right, y down, z forward; world x east, y up, z north.
Depth is metres, RGB is aligned to depth, and poses map camera coordinates to world.
This is a synthetic oracle, not a reconstruction implementation or coverage claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PlaneFixture:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_m: tuple[float, ...]
    rgb: tuple[tuple[int, int, int], ...]
    camera_to_world: tuple[tuple[float, ...], ...]
    floor_up: tuple[float, float, float]
    supported: tuple[bool, ...]


def make_fixture() -> PlaneFixture:
    """Return a 4x3 calibrated view of a coloured z=2 m plane; zero depth is invalid."""
    width, height = 4, 3
    depth = tuple(0.0 if i == 5 else 2.0 for i in range(width * height))
    rgb = tuple((x * 60, y * 80, 128) for y in range(height) for x in range(width))
    pose = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    return PlaneFixture(width, height, 2., 2., 1.5, 1., depth, rgb, pose,
                        (0., 1., 0.), tuple(value > 0 for value in depth))


def write_fixture(path: str | Path) -> None:
    """Write a small deterministic JSON artifact using only the standard library."""
    fixture = make_fixture()
    Path(path).write_text(json.dumps({name: getattr(fixture, name) for name in fixture.__dataclass_fields__},
                                     separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_fixture(Path(__file__).with_name("dense_plane_fixture.json"))
