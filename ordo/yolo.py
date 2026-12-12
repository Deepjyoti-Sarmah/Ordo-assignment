"""Ultralytics YOLO instance-segmentation adapter (optional ``detect`` group).

Ultralytics ships no type information, so this file is checked in basic mode
and every library value is narrowed to numpy/float before it leaves. The
library is imported lazily: checks and tests run without torch installed.
"""
# pyright: basic, reportMissingImports=false, reportMissingModuleSource=false

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ordo.objects import Detection, DetectorInfo


class YoloDetector:
    """COCO-pretrained YOLO segmentation on CPU, run fully offline.

    ``YOLO_OFFLINE`` is forced before import so ultralytics neither downloads
    weights nor sends usage events; the weights file must already exist.
    """

    def __init__(
        self,
        weights: Path,
        *,
        min_score: float,
        image_size: int,
        label_map: Mapping[str, str] | None = None,
        vocabulary: str = "coco",
    ) -> None:
        """``label_map`` renames detector classes and drops unnamed ones (None keeps all)."""
        if not weights.is_file():
            raise FileNotFoundError(
                f"{weights}: detector weights not found; see docs/objects.md to fetch them"
            )
        os.environ["YOLO_OFFLINE"] = "true"
        try:
            import torch
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "object detection needs the optional group: uv sync --group detect"
            ) from exc
        # YOLO() dispatches yoloe/-world weights to their model classes by file name.
        self._model = YOLO(str(weights))
        self._label_map = label_map
        self._min_score = min_score
        self._image_size = image_size
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        self._info = DetectorInfo(
            name=f"ultralytics YOLO ({weights.name}, vocabulary {vocabulary})",
            version=f"ultralytics {ultralytics.__version__}; torch {torch.__version__}",
            weights=weights.name,
            weights_sha256=digest,
            settings={
                "min_score": min_score,
                "image_size": image_size,
                "device": "cpu",
                "torch_threads": torch.get_num_threads(),
                "vocabulary": vocabulary,
            },
        )

    def describe(self) -> DetectorInfo:
        return self._info

    def detect(self, image_rgb: NDArray[np.uint8]) -> list[Detection]:
        bgr = np.ascontiguousarray(image_rgb[..., ::-1])
        result = self._model.predict(
            bgr,
            conf=self._min_score,
            imgsz=self._image_size,
            device="cpu",
            retina_masks=True,
            verbose=False,
        )[0]
        names: dict[int, str] = {int(k): str(v) for k, v in result.names.items()}
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = _to_numpy(boxes.xyxy)
        scores = _to_numpy(boxes.conf)
        classes = _to_numpy(boxes.cls).astype(np.int64)
        # Threshold in torch first: float64 full-resolution masks would cost ~22 MB each.
        masks = (
            None
            if result.masks is None
            else _to_numpy(result.masks.data > 0.5, dtype=np.bool_)
        )
        height, width = image_rgb.shape[:2]
        detections: list[Detection] = []
        for i in range(len(scores)):
            mask: NDArray[np.bool_] | None = None
            if masks is not None and masks[i].shape == (height, width):
                mask = np.ascontiguousarray(masks[i])
                mask.setflags(write=False)
            name = names[int(classes[i])]
            label = name if self._label_map is None else self._label_map.get(name)
            if label is None:
                continue
            left, top, right, bottom = (float(v) for v in xyxy[i])
            detections.append(
                Detection(
                    label=label,
                    score=float(scores[i]),
                    box_px=(left, top, right, bottom),
                    mask=mask,
                )
            )
        return detections


def _to_numpy(tensor: object, *, dtype: type = np.float64) -> NDArray[np.generic]:
    """Copy a torch tensor (or array) to a numpy array of ``dtype``."""
    cpu = getattr(tensor, "cpu", None)
    value = cpu() if callable(cpu) else tensor
    to_numpy = getattr(value, "numpy", None)
    return np.asarray(to_numpy() if callable(to_numpy) else value, dtype=dtype)
