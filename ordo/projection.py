"""Projection with the recorded poses, without alignment or scale correction."""

import numpy as np
from numpy.typing import NDArray

from ordo.capture import DepthObservation


def project_depth_to_world(observation: DepthObservation) -> NDArray[np.float64]:
    """Return a new (N, 3) XYZ array in native world metres, in raster order.

    Input is a validated observation with positive optical-axis depth, not ray
    length. Raster right/down/forward is +X/+Y/+Z in the export's optical
    camera frame. The legacy encoder already converted from ARKit's camera
    axes before storing the camera-to-world pose. Zero depths emit no point.
    """
    rows, cols = np.nonzero(observation.depth_m)
    depth_m = observation.depth_m[rows, cols]
    k = observation.intrinsics
    camera_xyz = np.column_stack(
        ((cols - k.cx) * depth_m / k.fx, (rows - k.cy) * depth_m / k.fy, depth_m)
    )
    pose = observation.camera_to_world
    return camera_xyz @ np.asarray(pose.rotation).T + pose.translation_m
