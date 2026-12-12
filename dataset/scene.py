"""Small, dependency-free reader for viewer-compatible scene manifests."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Evidence:
    frame_id: int
    caption: str | None = None
    image: str | None = None


@dataclass(frozen=True, slots=True)
class SceneObject:
    id: str
    label: str
    position_m: Vector3
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True, slots=True)
class Scene:
    version: int
    title: str
    up_axis: str
    path_m: tuple[Vector3, ...]
    objects: tuple[SceneObject, ...]


def _vector(value: object, where: str) -> Vector3:
    if not isinstance(value, list) or len(value) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise ValueError(f"{where} must be a finite three-number vector")
    return (float(value[0]), float(value[1]), float(value[2]))


def _safe_asset(root: Path, value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("evidence image must be a non-empty relative path")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"evidence path escapes dataset directory: {value}") from error
    return value


def load_scene(path: Path) -> Scene:
    """Load and validate the manifest and relative evidence paths; no media is opened."""
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("title"), str) or data.get("up_axis") not in ("y", "z"):
        raise ValueError("manifest requires version=1, string title, and up_axis y or z")
    root = path.parent
    raw_path, raw_objects = data.get("path_m", []), data.get("objects", [])
    if not isinstance(raw_path, list) or not isinstance(raw_objects, list):
        raise ValueError("path_m and objects must be arrays when present")
    objects: list[SceneObject] = []
    for i, raw in enumerate(raw_objects):
        if not isinstance(raw, dict) or not all(isinstance(raw.get(key), str) for key in ("id", "label")) or not isinstance(raw.get("evidence"), list):
            raise ValueError(f"objects[{i}] requires id, label, and evidence array")
        evidence: list[Evidence] = []
        for j, item in enumerate(raw["evidence"]):
            if not isinstance(item, dict) or type(item.get("frame_id")) is not int:
                raise ValueError(f"objects[{i}].evidence[{j}] requires integer frame_id")
            caption = item.get("caption")
            if caption is not None and not isinstance(caption, str):
                raise ValueError("evidence caption must be a string")
            image = _safe_asset(root, item.get("image"))
            evidence.append(Evidence(item["frame_id"], caption, image))
        objects.append(SceneObject(raw["id"], raw["label"], _vector(raw.get("position_m"), f"objects[{i}].position_m"), tuple(evidence)))
    return Scene(1, data["title"], data["up_axis"], tuple(_vector(point, "path_m") for point in raw_path), tuple(objects))
