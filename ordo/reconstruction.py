"""Compose capture, projection, and local artifact output."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ordo.capture import CaptureError, FrameId, read_capture
from ordo.projection import project_depth_to_world
from ordo.sample import (
    SAMPLE_DIRECTORY,
    SAMPLE_FRAME_IDS,
    ProjectedView,
    evaluate_sample,
)


class _FrameCounts(TypedDict):
    frame_id: FrameId
    valid_points: int
    omitted_zero_depth: int


def reconstruct(capture: Path, *, output: Path) -> None:
    """Validate the export and write an uncoloured XYZ PLY and JSON report.

    Validates all inputs, materializes exported points in frame/raster order
    (three selected views for the pinned sample, otherwise all views), and
    reports counts for the exported views. Raises CaptureError for invalid
    data or OSError for artifact I/O failure. Inconclusive evidence is an
    ordinary processing result.
    """
    use_recipe = capture.name == SAMPLE_DIRECTORY
    frames: list[_FrameCounts] = []
    clouds: list[NDArray[np.float64]] = []
    sample_views: dict[FrameId, ProjectedView] = {}
    for observation in read_capture(capture):
        if use_recipe and observation.frame_id not in SAMPLE_FRAME_IDS:
            continue
        xyz = project_depth_to_world(observation)
        if not np.isfinite(xyz).all():
            raise CaptureError(
                f"{capture}: frame {observation.frame_id}: non-finite world coordinates"
            )
        clouds.append(xyz)
        frames.append(
            {
                "frame_id": observation.frame_id,
                "valid_points": len(xyz),
                "omitted_zero_depth": observation.depth_m.size - len(xyz),
            }
        )
        if use_recipe:
            sample_views[observation.frame_id] = ProjectedView(
                observation=observation, world_xyz_m=xyz
            )
    sample = evaluate_sample(sample_views) if use_recipe else None
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        cloud_path, report_path = (
            Path(staging) / "cloud.ply",
            Path(staging) / "report.json",
        )
        _write_ply(cloud_path, clouds=clouds)
        report = {
            "status": sample.status if sample is not None else "inconclusive",
            "frames": frames,
            "geometry": asdict(sample)
            if sample is not None
            else {
                "status": "inconclusive",
                "reason": "No geometry recipe for this capture.",
            },
        }
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        cloud_path.replace(output / cloud_path.name)
        report_path.replace(output / report_path.name)


def _write_ply(path: Path, *, clouds: list[NDArray[np.float64]]) -> None:
    with path.open("wb") as stream:
        count = sum(len(xyz) for xyz in clouds)
        stream.write(
            f"ply\nformat binary_little_endian 1.0\ncomment native capture world metres\n"
            f"element vertex {count}\nproperty double x\nproperty double y\nproperty double z\n"
            "end_header\n".encode("ascii")
        )
        for xyz in clouds:
            stream.write(xyz.astype("<f8", copy=False).tobytes())
