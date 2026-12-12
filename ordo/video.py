"""Decoded RGB frames from a capture's video, streamed through ffmpeg."""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray


class VideoError(RuntimeError):
    """ffmpeg/ffprobe failed or the stream does not match its metadata."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RgbFrame:
    """One decoded frame: zero-based decode index, stream PTS, (H, W, 3) uint8 RGB.

    The image is the recorded raster; no display rotation is applied.
    """

    decoded_index: int
    pts_s: float | None
    image: NDArray[np.uint8]


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoInfo:
    width: int
    height: int
    pts_s: tuple[float | None, ...]
    """Best-effort PTS of every decoded frame, in decode-output order."""


def probe_video(path: Path) -> VideoInfo:
    """Return raster size and every decoded frame's PTS (one decode pass)."""
    try:
        stream = json.loads(
            _run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        frames: object = json.loads(
            _run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_frames",
                    "-show_entries",
                    "frame=best_effort_timestamp_time",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["frames"]
        if not isinstance(frames, list):
            raise ValueError("frames is not a list")
        pts = [_frame_pts(frame) for frame in cast(list[object], frames)]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise VideoError(f"{path}: unexpected ffprobe output: {exc}") from exc
    if not pts:
        raise VideoError(f"{path}: no decoded frames")
    return VideoInfo(width=width, height=height, pts_s=tuple(pts))


def read_frames(path: Path, *, info: VideoInfo, stride: int) -> Iterator[RgbFrame]:
    """Yield every ``stride``-th decoded frame (indices 0, stride, ...).

    Streams raw RGB from ffmpeg; only one full-resolution frame is held at a
    time. Fails if ffmpeg produces a different number of frames than probed.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    frame_bytes = info.width * info.height * 3
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert process.stdout is not None
        index = 0
        while True:
            chunk = process.stdout.read(frame_bytes)
            if not chunk:
                break
            if len(chunk) != frame_bytes:
                process.kill()
                raise VideoError(f"{path}: truncated frame {index}")
            if index % stride == 0:
                image = np.frombuffer(chunk, dtype=np.uint8).reshape(
                    info.height, info.width, 3
                )
                pts = info.pts_s[index] if index < len(info.pts_s) else None
                yield RgbFrame(decoded_index=index, pts_s=pts, image=image)
            index += 1
        stderr = (
            process.stderr.read().decode(errors="replace") if process.stderr else ""
        )
        if process.wait() != 0:
            raise VideoError(f"{path}: ffmpeg failed: {stderr.strip()}")
    if index != len(info.pts_s):
        raise VideoError(
            f"{path}: decoded {index} frames, probe reported {len(info.pts_s)}"
        )


def _frame_pts(frame: object) -> float | None:
    if not isinstance(frame, dict):
        raise ValueError("ffprobe frame is not an object")
    value = cast(dict[str, object], frame).get("best_effort_timestamp_time")
    return float(value) if isinstance(value, str) else None


def _run(command: list[str]) -> str:
    try:
        return subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise VideoError(f"{command[0]} failed: {exc}") from exc
