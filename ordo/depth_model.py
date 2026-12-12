"""Pinned monocular metric depth model, isolated behind ``estimate_depth_m``.

torch and transformers are the optional ``depth`` extra and are untyped for
Pyright's purposes, so they are imported dynamically here and every value
leaving this module is a validated NumPy array or plain JSON data.
"""

import hashlib
import importlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Apache-2.0 Small backbone fine-tuned on Hypersim (indoor, max 20 m).
MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
MODEL_REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"
WEIGHTS_FILE = "model.safetensors"
WEIGHTS_SHA256 = "e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3"
MODEL_CHOICES = ("depth-anything-v2-metric-indoor-small",)


class DepthModelError(RuntimeError):
    """The optional depth extra is missing or the pinned weights do not verify."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DepthAnythingV2Metric:
    """Loaded CPU model; construct with ``load_depth_anything``."""

    # Any is confined to these private handles: torch/transformers ship no
    # usable types; estimate_depth_m validates what it returns.
    _model: Any
    _processor: Any
    _torch: Any
    provenance: dict[str, object]

    def estimate_depth_m(
        self, rgb: NDArray[np.uint8], *, width: int, height: int
    ) -> NDArray[np.float32]:
        """Return (height, width) model depth in metres for an (H, W, 3) RGB image.

        The output is the model's metric prediction resized bilinearly to the
        target raster; it is assumed to be axial depth and is not scale-checked.
        """
        torch = self._torch
        inputs = self._processor(images=rgb, return_tensors="pt")
        with torch.inference_mode():
            outputs = self._model(**inputs)
        processed = self._processor.post_process_depth_estimation(
            outputs, target_sizes=[(height, width)]
        )
        depth: object = processed[0]["predicted_depth"].float().cpu().numpy()
        result = np.asarray(depth, dtype=np.float32).reshape(-1)
        if result.size != height * width:
            raise DepthModelError(f"unexpected model output for {width}×{height}")
        return result.reshape(height, width)


def load_depth_anything(*, cache_dir: Path | None) -> DepthAnythingV2Metric:
    """Download (once) and verify the pinned weights, then load on CPU."""
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise DepthModelError(
            "depth estimation needs the optional extra: uv sync --extra depth"
        ) from exc
    started = time.perf_counter()
    cache = str(cache_dir) if cache_dir is not None else None
    weights = Path(
        hub.hf_hub_download(
            MODEL_ID, WEIGHTS_FILE, revision=MODEL_REVISION, cache_dir=cache
        )
    )
    digest = _sha256(weights)
    if digest != WEIGHTS_SHA256:
        raise DepthModelError(f"{weights}: SHA-256 {digest} != pinned {WEIGHTS_SHA256}")
    processor = transformers.AutoImageProcessor.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=cache
    )
    model = transformers.AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=cache
    )
    model.eval()
    return DepthAnythingV2Metric(
        _model=model,
        _processor=processor,
        _torch=torch,
        provenance={
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "weights_file": WEIGHTS_FILE,
            "weights_sha256": digest,
            "torch_version": str(torch.__version__),
            "transformers_version": str(transformers.__version__),
            "torch_threads": int(torch.get_num_threads()),
            "device": "cpu",
            "load_seconds": round(time.perf_counter() - started, 3),
        },
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()
