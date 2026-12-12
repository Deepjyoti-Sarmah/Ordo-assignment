"""Eager, dependency-free reader for viewer-compatible scene manifests.

Coordinates remain in the declared axis convention; the loader never converts axes.
Evidence frame IDs follow JSON Schema's mathematical integer semantics, so integral
JSON floats such as 7.0 are accepted and narrowed to Python int in ``Evidence``.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit

Vector3 = tuple[float, float, float]


class SceneValidationError(ValueError):
    """A decoded manifest violates the dataset-v1 loader contract."""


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
    if not isinstance(value, list) or len(value) != 3:
        raise SceneValidationError(f"{where} must be a finite three-number vector")
    result: list[float] = []
    for index, number in enumerate(value):
        if type(number) not in (int, float):
            raise SceneValidationError(f"{where}[{index}] must be a finite number")
        try:
            converted = float(number)
        except (OverflowError, ValueError) as error:
            raise SceneValidationError(f"{where}[{index}] is outside the finite numeric range") from error
        if not math.isfinite(converted):
            raise SceneValidationError(f"{where}[{index}] must be finite")
        result.append(converted)
    return (result[0], result[1], result[2])


def _safe_asset(root: Path, value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SceneValidationError(f"{where} must be a non-empty relative path")
    # Manifest references are local paths, not network URLs or platform-specific paths.
    if re.match(r"^[A-Za-z]:", value):
        raise SceneValidationError(f"{where} must be a local relative path, not drive-qualified")
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or value.startswith("//"):
        raise SceneValidationError(f"{where} must not be a URL")
    if "\\" in value or PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise SceneValidationError(f"{where} must be a local relative path")
    if any(part == ".." for part in PurePosixPath(value).parts):
        raise SceneValidationError(f"{where} escapes dataset directory")
    root_resolved = root.resolve()
    candidate = (root_resolved / value).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as error:
        raise SceneValidationError(f"{where} escapes dataset directory") from error
    return value


def load_scene(path: Path) -> Scene:
    """Eagerly decode and validate the full manifest; referenced images are not opened."""
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise SceneValidationError("manifest requires integer version=1")
    if not isinstance(data.get("title"), str) or data.get("up_axis") not in ("y", "z"):
        raise SceneValidationError("manifest requires string title and up_axis y or z")
    root = path.parent
    raw_path, raw_objects = data.get("path_m", []), data.get("objects", [])
    if not isinstance(raw_path, list) or not isinstance(raw_objects, list):
        raise SceneValidationError("path_m and objects must be arrays when present")
    objects: list[SceneObject] = []
    for i, raw in enumerate(raw_objects):
        if not isinstance(raw, dict) or not all(isinstance(raw.get(key), str) for key in ("id", "label")) or not isinstance(raw.get("evidence"), list):
            raise SceneValidationError(f"objects[{i}] requires id, label, and evidence array")
        evidence: list[Evidence] = []
        for j, item in enumerate(raw["evidence"]):
            where = f"objects[{i}].evidence[{j}]"
            if not isinstance(item, dict):
                raise SceneValidationError(f"{where} must be an object")
            frame_id = item.get("frame_id")
            valid_frame_id = isinstance(frame_id, int) and not isinstance(frame_id, bool)
            if isinstance(frame_id, float):
                valid_frame_id = math.isfinite(frame_id) and frame_id.is_integer()
            if not valid_frame_id:
                raise SceneValidationError(f"{where}.frame_id must be an integer-valued JSON number")
            caption = item.get("caption")
            if "caption" in item and not isinstance(caption, str):
                raise SceneValidationError(f"{where}.caption must be a string when present")
            image = _safe_asset(root, item["image"], f"{where}.image") if "image" in item else None
            evidence.append(Evidence(int(frame_id), caption, image))
        objects.append(SceneObject(raw["id"], raw["label"], _vector(raw.get("position_m"), f"objects[{i}].position_m"), tuple(evidence)))
    return Scene(1, data["title"], data["up_axis"], tuple(_vector(point, f"path_m[{i}]") for i, point in enumerate(raw_path)), tuple(objects))
