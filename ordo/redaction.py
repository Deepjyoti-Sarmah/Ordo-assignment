"""Detect people with a COCO detector and blur them before an image is saved.

The detector is YOLOX-S (COCO, ONNX, from opencv_zoo) run through OpenCV DNN
on the CPU. Only the COCO `person` class is used. The weights file is local
and pinned by SHA-256; nothing is downloaded and no image leaves the process.
Detection is not proof of redaction: missed people stay visible, so outputs
still need human review before they leave the machine.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

YOLOX_S_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
_INPUT = 640
_STRIDES = (8, 16, 32)
_PERSON = 0  # COCO class index
_NMS_IOU = 0.45
_BOX_GROWTH = 0.15  # widen each box so blur covers limbs and hair at the edge


class RedactionError(RuntimeError):
    """The detector weights are missing, unverified, or unreadable."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PersonBox:
    """Axis-aligned box in source-image pixels (x0, y0 inclusive; x1, y1 exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int
    score: float


class PersonDetector:
    """YOLOX-S person detector; one instance owns one OpenCV network."""

    def __init__(self, weights: Path, *, min_score: float = 0.25) -> None:
        """Load `weights` after checking its SHA-256.

        `min_score` is deliberately low: a false blur costs little, a missed
        person is a privacy failure.
        """
        if not weights.is_file():
            raise RedactionError(f"{weights}: person detector weights not found")
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest != YOLOX_S_SHA256:
            raise RedactionError(f"{weights}: unexpected SHA-256 {digest}")
        self._net = cv2.dnn.readNetFromONNX(str(weights))
        self._min_score = min_score
        grids: list[NDArray[np.float32]] = []
        strides: list[NDArray[np.float32]] = []
        for stride in _STRIDES:
            side = _INPUT // stride
            ys, xs = np.mgrid[0:side, 0:side]
            grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2).astype(np.float32))
            strides.append(np.full((side * side, 1), stride, np.float32))
        self._grid = np.concatenate(grids)
        self._stride = np.concatenate(strides)

    def detect(self, rgb: NDArray[np.uint8]) -> list[PersonBox]:
        """Return person boxes for one (H, W, 3) RGB image, grown by 15%."""
        height, width = rgb.shape[:2]
        ratio = min(_INPUT / height, _INPUT / width)
        resized = cv2.resize(
            rgb,
            (round(width * ratio), round(height * ratio)),
            interpolation=cv2.INTER_LINEAR,
        )
        canvas = np.full((_INPUT, _INPUT, 3), 114, np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        blob = canvas.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        self._net.setInput(blob)
        raw = np.asarray(self._net.forward(), dtype=np.float32).reshape(-1, 85)
        centre = (raw[:, :2] + self._grid) * self._stride
        size = np.exp(raw[:, 2:4]) * self._stride
        score = raw[:, 4] * raw[:, 5 + _PERSON]
        keep = score >= self._min_score
        if not np.any(keep):
            return []
        centre, size, score = centre[keep] / ratio, size[keep] / ratio, score[keep]
        xywh = np.column_stack((centre - size / 2, size))
        chosen = cv2.dnn.NMSBoxes(
            [[float(v) for v in row] for row in xywh],
            [float(s) for s in score],
            self._min_score,
            _NMS_IOU,
        )
        boxes: list[PersonBox] = []
        for i in np.asarray(chosen, dtype=np.int64).reshape(-1):
            x, y, w, h = xywh[i]
            gx, gy = w * _BOX_GROWTH / 2, h * _BOX_GROWTH / 2
            boxes.append(
                PersonBox(
                    x0=max(0, int(np.floor(x - gx))),
                    y0=max(0, int(np.floor(y - gy))),
                    x1=min(width, int(np.ceil(x + w + gx))),
                    y1=min(height, int(np.ceil(y + h + gy))),
                    score=float(score[i]),
                )
            )
        return boxes


def person_mask(shape: tuple[int, int], boxes: list[PersonBox]) -> NDArray[np.bool_]:
    """Boolean (H, W) mask, True inside any person box."""
    mask = np.zeros(shape, dtype=np.bool_)
    for box in boxes:
        mask[box.y0 : box.y1, box.x0 : box.x1] = True
    return mask


def blur_people(rgb: NDArray[np.uint8], boxes: list[PersonBox]) -> NDArray[np.uint8]:
    """Return a copy with each box replaced by a heavy blur (unrecognisable).

    The box is pixelated to 1/40 of its size (at least 2 cells), then
    smoothed, so even a face filling the frame is reduced to a few blobs.
    """
    out = rgb.copy()
    for box in boxes:
        region = out[box.y0 : box.y1, box.x0 : box.x1]
        if region.size == 0:
            continue
        small = cv2.resize(
            region,
            (max(2, region.shape[1] // 40), max(2, region.shape[0] // 40)),
            interpolation=cv2.INTER_AREA,
        )
        coarse = cv2.resize(
            small, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        out[box.y0 : box.y1, box.x0 : box.x1] = cv2.GaussianBlur(coarse, (0, 0), 3.0)
    return out
