"""Dense depth from a fisheye stereo pair: rectify, run SGBM, back-project.

Intrinsics are OpenCV fisheye (equidistant) K and D = (k1..k4), the same
parameterisation as COLMAP's OPENCV_FISHEYE. `right_from_left` maps
left-camera coordinates to right-camera ones (x_r = R x_l + t), so its
translation fixes the units of every depth produced here: SfM units until a
metric scale is applied.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class FisheyeIntrinsics:
    """OpenCV fisheye K (3×3) and D (4,) for one raster size (width, height)."""

    k: NDArray[np.float64]
    d: NDArray[np.float64]
    size: tuple[int, int]

    @staticmethod
    def from_colmap(
        params: NDArray[np.float64], size: tuple[int, int]
    ) -> "FisheyeIntrinsics":
        """Build from COLMAP OPENCV_FISHEYE params fx, fy, cx, cy, k1, k2, k3, k4."""
        if params.shape != (8,):
            raise ValueError(
                f"expected 8 OPENCV_FISHEYE parameters, got {params.shape}"
            )
        fx, fy, cx, cy = params[:4]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        return FisheyeIntrinsics(k=k, d=params[4:].astype(np.float64).copy(), size=size)


@dataclass(frozen=True, slots=True, kw_only=True)
class Rectification:
    """Remap tables and geometry of one rectified stereo rig.

    `left_rect_from_left` rotates left-camera coordinates into the rectified
    left frame. `focal_px` and `baseline` (SfM units) give depth = f·B / d.
    The maps are owned by this record and must not be mutated.
    """

    size: tuple[int, int]
    left_maps: tuple[NDArray[np.int16], NDArray[np.uint16]]
    right_maps: tuple[NDArray[np.int16], NDArray[np.uint16]]
    left_rect_from_left: NDArray[np.float64]
    focal_px: float
    principal_px: tuple[float, float]
    baseline: float


def rectify_fisheye_rig(
    left: FisheyeIntrinsics,
    right: FisheyeIntrinsics,
    *,
    right_from_left: NDArray[np.float64],
    output_size: tuple[int, int],
    fov_scale: float = 1.0,
) -> Rectification:
    """Compute fisheye stereo rectification (zero disparity at infinity).

    Rectified views are pinhole, so the far periphery of a very wide lens is
    cropped; `fov_scale` > 1 keeps more of it at lower pixel density.
    """
    rotation = right_from_left[:3, :3]
    translation = right_from_left[:3, 3]
    r1, r2, _, _, _ = cv2.fisheye.stereoRectify(
        left.k,
        left.d,
        right.k,
        right.d,
        left.size,
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        newImageSize=output_size,
        balance=0.0,
        fov_scale=fov_scale,
    )
    # Only the rectifying rotations are taken from OpenCV. Its fitted new
    # camera matrix collapses (focal ~1e-3 px) when the rig has several degrees
    # of relative rotation, as the RS rig does, so both rectified views use
    # the left focal / fov_scale at the raster centre instead.
    focal = float(left.k[0, 0]) / fov_scale
    centre = ((output_size[0] - 1) / 2, (output_size[1] - 1) / 2)
    projection = np.array(
        [[focal, 0.0, centre[0]], [0.0, focal, centre[1]], [0.0, 0.0, 1.0]]
    )
    left_maps = cv2.fisheye.initUndistortRectifyMap(
        left.k, left.d, r1, projection, output_size, cv2.CV_16SC2
    )
    right_maps = cv2.fisheye.initUndistortRectifyMap(
        right.k, right.d, r2, projection, output_size, cv2.CV_16SC2
    )
    return Rectification(
        size=output_size,
        left_maps=(
            np.asarray(left_maps[0], np.int16),
            np.asarray(left_maps[1], np.uint16),
        ),
        right_maps=(
            np.asarray(right_maps[0], np.int16),
            np.asarray(right_maps[1], np.uint16),
        ),
        left_rect_from_left=np.asarray(r1, dtype=np.float64),
        focal_px=focal,
        principal_px=centre,
        baseline=float(np.linalg.norm(translation)),
    )


def rectify_pair(
    left_rgb: NDArray[np.uint8], right_rgb: NDArray[np.uint8], rig: Rectification
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Remap one (H, W, 3) pair into the rectified rasters (new arrays)."""
    left = cv2.remap(left_rgb, *rig.left_maps, interpolation=cv2.INTER_LINEAR)
    right = cv2.remap(right_rgb, *rig.right_maps, interpolation=cv2.INTER_LINEAR)
    return np.asarray(left, np.uint8), np.asarray(right, np.uint8)


@dataclass(frozen=True, slots=True, kw_only=True)
class RowCheck:
    """Row disagreement of feature matches across a rectified pair (pixels)."""

    matches: int
    median_abs_dy_px: float
    p90_abs_dy_px: float


def check_rectified_rows(
    left_rgb: NDArray[np.uint8], right_rgb: NDArray[np.uint8]
) -> RowCheck:
    """Measure |dy| of cross-checked ORB matches; good rectification is < 1 px."""
    orb = cv2.ORB.create(nfeatures=2000)
    kp_l, d_l = orb.detectAndCompute(cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY), None)
    kp_r, d_r = orb.detectAndCompute(cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY), None)
    if not kp_l or not kp_r:
        return RowCheck(
            matches=0, median_abs_dy_px=float("nan"), p90_abs_dy_px=float("nan")
        )
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d_l, d_r)
    dy = np.array(
        [abs(kp_l[m.queryIdx].pt[1] - kp_r[m.trainIdx].pt[1]) for m in matches]
    )
    dy = dy[dy < 20]  # ignore gross mismatches
    if len(dy) == 0:
        return RowCheck(
            matches=0, median_abs_dy_px=float("nan"), p90_abs_dy_px=float("nan")
        )
    return RowCheck(
        matches=len(dy),
        median_abs_dy_px=float(np.median(dy)),
        p90_abs_dy_px=float(np.percentile(dy, 90)),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class DepthPoints:
    """Back-projected stereo points in the (unrectified) left camera frame.

    `xyz` (N, 3) float64 in SfM units, `rgb` (N, 3) uint8 from the rectified
    left image, `pixels` (N, 2) int64 rectified (col, row). Owned arrays.
    """

    xyz: NDArray[np.float64]
    rgb: NDArray[np.uint8]
    pixels: NDArray[np.int64]
    valid_disparities: int


def stereo_depth_points(
    left_rect: NDArray[np.uint8],
    right_rect: NDArray[np.uint8],
    rig: Rectification,
    *,
    min_disparity_px: float = 3.0,
    num_disparities: int = 96,
    exclude: NDArray[np.bool_] | None = None,
) -> DepthPoints:
    """Run StereoSGBM on a rectified pair and back-project accepted pixels.

    Pixels with disparity below `min_disparity_px` are dropped: their depth
    error grows as 1/d², and the cut bounds range to f·B/min_disparity_px.
    `exclude` (H, W) marks pixels to drop (e.g. people).
    """
    block = 5
    sgbm = cv2.StereoSGBM.create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block,
        P1=8 * 3 * block * block,
        P2=32 * 3 * block * block,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    grey_l = cv2.cvtColor(left_rect, cv2.COLOR_RGB2GRAY)
    grey_r = cv2.cvtColor(right_rect, cv2.COLOR_RGB2GRAY)
    disparity = np.asarray(sgbm.compute(grey_l, grey_r), np.float64) / 16.0
    valid = disparity >= min_disparity_px
    # The left border has no right-image support for the full search range.
    valid[:, :num_disparities] = False
    if exclude is not None:
        valid &= ~exclude
    rows, cols = np.nonzero(valid)
    d = disparity[rows, cols]
    z = rig.focal_px * rig.baseline / d
    cx, cy = rig.principal_px
    rect_xyz = np.column_stack(
        ((cols - cx) * z / rig.focal_px, (rows - cy) * z / rig.focal_px, z)
    )
    xyz = rect_xyz @ rig.left_rect_from_left  # R1ᵀ applied to row vectors
    return DepthPoints(
        xyz=xyz,
        rgb=left_rect[rows, cols].copy(),
        pixels=np.column_stack((cols, rows)).astype(np.int64),
        valid_disparities=len(rows),
    )
