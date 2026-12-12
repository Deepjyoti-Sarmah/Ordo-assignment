"""Eager, dependency-free reader for viewer-compatible scene manifests.

Coordinates remain in the declared axis convention; the loader never converts axes.
Frame IDs are exact JSON integers from 0 through JavaScript's maximum safe integer.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import cast
from urllib.parse import urlsplit

Vector3 = tuple[float, float, float]


MAX_FRAME_ID = 9_007_199_254_740_991
SFM_UNITS = "SfM units (scale unknown)"
SFM_LENGTH_UNITS = "sfm"
"""Suffix `ordo sfm` uses in keys, columns and free-text declarations (`units sfm`)."""

_UNITS_TOKEN = re.compile(r"\bunits?\b\s*[:=]?\s*([A-Za-z]+)", re.IGNORECASE)
_METRIC_WORD = re.compile(r"\b(?:metres?|meters?|metric)\b", re.IGNORECASE)
_METRIC_TOKENS = frozenset({"m", "metre", "metres", "meter", "meters", "metric"})


def declared_length_units(text: str) -> frozenset[str]:
    """Length units a free-text declaration names, as lowercase suffixes.

    `units sfm` gives "sfm"; `units m`, "metres", "meters" or "metric" anywhere
    give "m"; any other `units <word>` gives that word. An empty result means the
    text declares nothing. Callers decide which set is consistent; this only reads.
    """
    found = {
        "m" if token.lower() in _METRIC_TOKENS else token.lower()
        for token in _UNITS_TOKEN.findall(text)
    }
    if _METRIC_WORD.search(text):
        found.add("m")
    return frozenset(found)


def exact_integer(value: object) -> int | None:
    """Return an exact mathematical integer, excluding booleans and non-finite decimals."""
    if type(value) is int:
        return value
    if (
        isinstance(value, Decimal)
        and value.is_finite()
        and value == value.to_integral_value()
    ):
        return int(value)
    return None


class SceneValidationError(ValueError):
    """A decoded manifest violates the dataset-v1 loader contract."""


@dataclass(frozen=True, slots=True)
class Evidence:
    frame_id: int
    caption: str | None = None
    image: str | None = None
    timestamp_s: float | None = None
    bbox_px: tuple[float, float, float, float] | None = None
    sha256: str | None = None
    review: str | None = None


@dataclass(frozen=True, slots=True)
class SceneObject:
    """Position and AABB (min, max) in the parent Scene's frame and units."""

    id: str
    label: str
    position: Vector3
    evidence: tuple[Evidence, ...]
    aabb: tuple[Vector3, Vector3] | None = None
    views: int | None = None
    confidence: float | None = None
    support: str | None = None

    @property
    def position_m(self) -> Vector3:
        """Legacy alias for position; does not convert the parent Scene's units."""
        return self.position

    @property
    def aabb_m(self) -> tuple[Vector3, Vector3] | None:
        """Legacy alias for aabb; does not convert the parent Scene's units."""
        return self.aabb


@dataclass(frozen=True, slots=True)
class Scene:
    """Immutable scene metadata; units apply to the path and all object geometry."""

    version: int
    title: str
    up_axis: str
    path: tuple[Vector3, ...]
    objects: tuple[SceneObject, ...]
    units: str

    @property
    def path_m(self) -> tuple[Vector3, ...]:
        """Legacy alias for path; does not convert units."""
        return self.path


def json_object(value: object, where: str) -> Mapping[str, object]:
    """Require a JSON object; field values still need validation."""
    if isinstance(value, dict):
        fields = cast("Mapping[object, object]", value)
        if all(isinstance(key, str) for key in fields):
            return cast("Mapping[str, object]", fields)
    raise SceneValidationError(f"{where} must be an object")


def json_array(value: object, where: str) -> Sequence[object]:
    """Require a JSON array; elements still need validation."""
    if not isinstance(value, list):
        raise SceneValidationError(f"{where} must be an array")
    return cast("Sequence[object]", value)


def _vector(value: object, where: str) -> Vector3:
    items = json_array(value, where)
    if len(items) != 3:
        raise SceneValidationError(f"{where} must be a three-number vector")
    x, y, z = (finite_number(number, f"{where}[{i}]") for i, number in enumerate(items))
    return x, y, z


def _resolve_checked(path: Path) -> Path:
    """Resolve components manually so symlink loops are caught even before a missing leaf."""
    absolute = path.absolute()
    parts = absolute.parts
    resolved = Path(parts[0])
    seen: set[Path] = set()
    for part in parts[1:]:
        candidate = resolved / part
        if candidate.is_symlink():
            target = candidate.resolve(strict=False)
            if target in seen or target == candidate:
                raise RuntimeError("cyclic symbolic link")
            seen.add(target)
            # strict resolution detects cycles through existing links independently of leaf existence.
            candidate.resolve(strict=True)
        resolved = candidate.resolve(strict=False)
    return resolved


def _safe_asset(root: Path, value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SceneValidationError(f"{where} must be a non-empty relative path")
    # Manifest references are local paths, not network URLs or platform-specific paths.
    if re.match(r"^[A-Za-z]:", value):
        raise SceneValidationError(
            f"{where} must be a local relative path, not drive-qualified"
        )
    try:
        parsed = urlsplit(value)
    except ValueError as error:
        raise SceneValidationError(
            f"{where} is not a valid local relative path: {error}"
        ) from error
    if parsed.scheme or parsed.netloc or value.startswith("//"):
        raise SceneValidationError(f"{where} must not be a URL/local relative path")
    if (
        "\\" in value
        or PureWindowsPath(value).is_absolute()
        or PurePosixPath(value).is_absolute()
    ):
        raise SceneValidationError(f"{where} must be a local relative path")
    if any(part == ".." for part in PurePosixPath(value).parts):
        raise SceneValidationError(f"{where} escapes dataset directory")
    root_resolved = root.resolve()
    try:
        unresolved = root_resolved / value
        candidate = _resolve_checked(unresolved)
    except (OSError, RuntimeError, ValueError) as error:
        raise SceneValidationError(
            f"{where} cannot be resolved safely (invalid or cyclic link): {error}"
        ) from error
    try:
        candidate.relative_to(root_resolved)
    except ValueError as error:
        raise SceneValidationError(f"{where} escapes dataset directory") from error
    return value


def finite_number(value: object, where: str) -> float:
    """Return a finite float from a JSON number (never a boolean or string)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise SceneValidationError(f"{where} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as error:
        raise SceneValidationError(
            f"{where} is outside the finite numeric range"
        ) from error
    if not math.isfinite(converted):
        raise SceneValidationError(f"{where} must be finite")
    return converted


def _inventory_evidence(
    item: Mapping[str, object], where: str
) -> tuple[
    float | None, tuple[float, float, float, float] | None, str | None, str | None
]:
    """Optional inventory evidence fields: pose-clock time, image-pixel box, digest, review state."""
    timestamp = (
        finite_number(item["timestamp_s"], f"{where}.timestamp_s")
        if "timestamp_s" in item
        else None
    )
    box = None
    if "bbox_px" in item:
        raw_box = json_array(item["bbox_px"], f"{where}.bbox_px")
        if len(raw_box) != 4:
            raise SceneValidationError(
                f"{where}.bbox_px must be [left, top, right, bottom]"
            )
        left, top, right, bottom = (
            finite_number(v, f"{where}.bbox_px") for v in raw_box
        )
        if right < left or bottom < top:
            raise SceneValidationError(
                f"{where}.bbox_px must have right >= left and bottom >= top"
            )
        box = (left, top, right, bottom)
    digest = item.get("sha256")
    if "sha256" in item and not (
        isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise SceneValidationError(
            f"{where}.sha256 must be a lowercase SHA-256 hex digest"
        )
    review = item.get("review")
    if "review" in item and review not in ("pending_human_review", "approved"):
        raise SceneValidationError(
            f"{where}.review must be pending_human_review or approved"
        )
    return (
        timestamp,
        box,
        digest if isinstance(digest, str) else None,
        review if isinstance(review, str) else None,
    )


def _inventory_object(
    raw: Mapping[str, object], where: str
) -> tuple[tuple[Vector3, Vector3] | None, int | None, float | None, str | None]:
    """Optional instance fields; the legacy AABB keys use scene units."""
    aabb = None
    if "aabb_m" in raw:
        box = json_object(raw["aabb_m"], f"{where}.aabb_m")
        low, high = (
            _vector(box.get("min_m"), f"{where}.aabb_m.min_m"),
            _vector(box.get("max_m"), f"{where}.aabb_m.max_m"),
        )
        if any(a > b for a, b in zip(low, high, strict=True)):
            raise SceneValidationError(f"{where}.aabb_m.min_m must not exceed max_m")
        aabb = (low, high)
    views = exact_integer(raw.get("views")) if "views" in raw else None
    if "views" in raw and (views is None or views < 1):
        raise SceneValidationError(f"{where}.views must be a positive integer")
    confidence = (
        finite_number(raw["confidence"], f"{where}.confidence")
        if "confidence" in raw
        else None
    )
    if confidence is not None and not 0 <= confidence <= 1:
        raise SceneValidationError(f"{where}.confidence must be within [0, 1]")
    support = raw.get("support")
    if "support" in raw and support not in ("supported", "unsupported"):
        raise SceneValidationError(f"{where}.support must be supported or unsupported")
    return aabb, views, confidence, support if isinstance(support, str) else None


def _check_sfm_declarations(data: Mapping[str, object], *, path_key: str) -> None:
    """Reject scale-unknown manifests whose other unit declarations contradict them.

    The one sanctioned metric-looking name is the `ordo objects --walk` inventory:
    it keeps the legacy `path_m` key but declares `length_units: "sfm"`.
    """
    length_units = data.get("length_units")
    if "length_units" in data and length_units != SFM_LENGTH_UNITS:
        raise SceneValidationError(
            f"length_units {length_units!r} contradicts units {SFM_UNITS!r}"
            f" (expected {SFM_LENGTH_UNITS!r})"
        )
    if path_key == "path_m" and "path_m" in data and length_units is None:
        raise SceneValidationError(
            f"path_m is a metric key but units are {SFM_UNITS!r}; use path_sfm"
            ' (only inventories that declare length_units "sfm" may keep path_m)'
        )
    declarations: list[tuple[str, object]] = [("title", data.get("title"))]
    capture = data.get("capture")
    if "capture" in data:
        declarations.append(
            (
                "capture.coordinate_frame",
                json_object(capture, "capture").get("coordinate_frame"),
            )
        )
    for field, text in declarations:
        if not isinstance(text, str):
            continue
        declared = declared_length_units(text)
        if declared - {SFM_LENGTH_UNITS}:
            raise SceneValidationError(
                f"{field} declares units {sorted(declared)} but units are {SFM_UNITS!r}"
            )


def decode_json(text: str) -> object:
    """Decode JSON preserving decimal tokens exactly; reject non-standard NaN/infinity."""
    try:
        return json.loads(
            text,
            parse_float=Decimal,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"invalid JSON numeric constant {token}")
            ),
        )
    except (json.JSONDecodeError, InvalidOperation, ValueError) as error:
        raise SceneValidationError(f"invalid JSON manifest: {error}") from error


def load_scene(path: Path) -> Scene:
    """Materialize path and objects in manifest order, without opening images.

    All geometry inherits Scene.units and the declared axes. Legacy inventory
    JSON keys path_m, position_m and aabb_m do not override declared units.
    A scale-unknown manifest must use path_sfm, except an inventory that keeps
    path_m and declares length_units "sfm"; its title, length_units and
    capture.coordinate_frame must not declare other units.
    Raises SceneValidationError for invalid data, or OSError on read failure.
    """
    data = json_object(decode_json(path.read_text(encoding="utf-8")), str(path))
    version = exact_integer(data.get("version"))
    if version != 1:
        raise SceneValidationError("manifest requires integer version=1")
    title, up_axis = data.get("title"), data.get("up_axis")
    if (
        not isinstance(title, str)
        or not isinstance(up_axis, str)
        or up_axis not in ("y", "z")
    ):
        raise SceneValidationError("manifest requires string title and up_axis y or z")
    units = data.get("units", "m")
    if not isinstance(units, str) or not units.strip():
        raise SceneValidationError("units must be a non-empty string")
    if (
        "path_sfm" in data or data.get("length_units") == SFM_LENGTH_UNITS
    ) and units != SFM_UNITS:
        raise SceneValidationError(
            f"SfM geometry requires explicit units {SFM_UNITS!r}"
        )
    path_key = "path_m"
    if "path_sfm" in data:
        if "path_m" in data:
            raise SceneValidationError(
                "manifest cannot contain both path_m and path_sfm"
            )
        path_key = "path_sfm"
    if units == SFM_UNITS:
        _check_sfm_declarations(data, path_key=path_key)
    raw_path = json_array(data.get(path_key, []), path_key)
    objects: list[SceneObject] = []
    for i, value in enumerate(json_array(data.get("objects", []), "objects")):
        location = f"objects[{i}]"
        raw = json_object(value, location)
        object_id, label = raw.get("id"), raw.get("label")
        if not isinstance(object_id, str) or not isinstance(label, str):
            raise SceneValidationError(f"{location} requires string id and label")
        evidence: list[Evidence] = []
        for j, entry in enumerate(
            json_array(raw.get("evidence"), f"{location}.evidence")
        ):
            where = f"{location}.evidence[{j}]"
            item = json_object(entry, where)
            frame_id = exact_integer(item.get("frame_id"))
            if frame_id is None or not 0 <= frame_id <= MAX_FRAME_ID:
                raise SceneValidationError(
                    f"{where}.frame_id must be an exact JSON integer in [0, {MAX_FRAME_ID}] (JavaScript safe integer range)"
                )
            caption = item.get("caption")
            if "caption" in item and not isinstance(caption, str):
                raise SceneValidationError(
                    f"{where}.caption must be a string when present"
                )
            image = (
                _safe_asset(path.parent, item["image"], f"{where}.image")
                if "image" in item
                else None
            )
            evidence.append(
                Evidence(
                    frame_id,
                    caption if isinstance(caption, str) else None,
                    image,
                    *_inventory_evidence(item, where),
                )
            )
        objects.append(
            SceneObject(
                object_id,
                label,
                _vector(raw.get("position_m"), f"{location}.position_m"),
                tuple(evidence),
                *_inventory_object(raw, location),
            )
        )
    points = tuple(
        _vector(point, f"{path_key}[{i}]") for i, point in enumerate(raw_path)
    )
    return Scene(
        version=version,
        title=title,
        up_axis=up_axis,
        path=points,
        objects=tuple(objects),
        units=units,
    )
