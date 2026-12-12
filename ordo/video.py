"""Read the capture's rgb.mp4 through ffprobe/ffmpeg subprocesses.

Both functions ignore the MP4 edit list on purpose: Stray Scanner encodes one
sample per saved frame, but the container's edit list can hide the first
sample from a default decode (the pinned sample presents 411 of 412). The
pairing rule in `ordo.pairing` decides what a sample ordinal means.
"""

import json
import subprocess
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray


class VideoError(ValueError):
    """The video is unreadable or its metadata is malformed."""


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoStream:
    """First video stream metadata.

    `sample_pts_s` holds every encoded sample's presentation time in seconds
    in presentation order, edit list ignored. `edit_list_presented` counts
    samples whose edit-list presentation time is nonnegative, i.e. those a
    default decoder shows.
    """

    path: Path
    width: int
    height: int
    sample_pts_s: tuple[float, ...]
    edit_list_presented: int


def probe_video(path: Path) -> VideoStream:
    """Return stream size and sample timing; raises VideoError on failure."""
    stream = _ffprobe_json(
        path, ["-show_entries", "stream=width,height", "-select_streams", "v:0"]
    ).get("streams")
    raw = _packet_pts(path, ignore_edit_list=True)
    edited = _packet_pts(path, ignore_edit_list=False)
    streams = _objects(stream, context=f"{path}: streams")
    if len(streams) != 1:
        raise VideoError(f"{path}: expected one video stream")
    width, height = streams[0].get("width"), streams[0].get("height")
    if (
        not isinstance(width, int)
        or not isinstance(height, int)
        or min(width, height) <= 0
    ):
        raise VideoError(f"{path}: invalid video raster")
    return VideoStream(
        path=path,
        width=width,
        height=height,
        sample_pts_s=tuple(sorted(raw)),
        edit_list_presented=sum(1 for pts in edited if pts >= 0),
    )


def iter_rgb(path: Path, *, width: int, height: int) -> Generator[NDArray[np.uint8]]:
    """Stream every encoded sample (edit list ignored) resized to width×height.

    Yields owned (height, width, 3) uint8 sRGB arrays in presentation order,
    one at a time; area resampling averages each output pixel's footprint.
    Closing the generator early stops ffmpeg.
    Raises VideoError if ffmpeg fails or the stream ends mid-frame.
    """
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-ignore_editlist",
        "1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-vf",
        f"scale={width}:{height}:flags=area",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    frame_bytes = width * height * 3
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    except OSError as exc:
        raise VideoError(f"{path}: cannot start ffmpeg: {exc}") from exc
    assert process.stdout is not None and process.stderr is not None
    try:
        while chunk := process.stdout.read(frame_bytes):
            if len(chunk) != frame_bytes:
                raise VideoError(f"{path}: truncated decoded frame")
            yield np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3).copy()
        error = process.stderr.read().decode(errors="replace").strip()
        if process.wait() != 0:
            raise VideoError(f"{path}: ffmpeg decode failed: {error}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()


def _packet_pts(path: Path, *, ignore_edit_list: bool) -> list[float]:
    flags = ["-ignore_editlist", "1"] if ignore_edit_list else []
    packets = _ffprobe_json(
        path,
        [*flags, "-select_streams", "v:0", "-show_entries", "packet=pts_time"],
    ).get("packets")
    values: list[float] = []
    for packet in _objects(packets, context=f"{path}: packets"):
        pts = packet.get("pts_time")
        if not isinstance(pts, str):
            raise VideoError(f"{path}: packet without presentation time")
        values.append(float(pts))
    if not values:
        raise VideoError(f"{path}: no video packets")
    return values


def _objects(value: object, *, context: str) -> list[dict[str, object]]:
    """Narrow decoded JSON to a list of string-keyed objects."""
    if not isinstance(value, list):
        raise VideoError(f"{context}: expected an array")
    result: list[dict[str, object]] = []
    for item in cast(list[object], value):
        if not isinstance(item, dict):
            raise VideoError(f"{context}: expected objects")
        result.append({str(k): v for k, v in cast(dict[object, object], item).items()})
    return result


def _ffprobe_json(path: Path, arguments: list[str]) -> dict[str, object]:
    if not path.is_file():
        raise VideoError(f"{path}: video file not found")
    command = ["ffprobe", "-v", "error", *arguments, "-of", "json", str(path)]
    try:
        result = subprocess.run(command, capture_output=True, check=True, text=True)
        decoded: object = json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise VideoError(f"{path}: ffprobe failed: {exc}") from exc
    if not isinstance(decoded, dict):
        raise VideoError(f"{path}: ffprobe output is not an object")
    return {str(k): v for k, v in cast(dict[object, object], decoded).items()}
