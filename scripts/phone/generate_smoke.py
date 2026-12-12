#!/usr/bin/env python3
"""Create a deterministic translated-texture video for a local pycolmap smoke run."""
from __future__ import annotations

import argparse
import random
import subprocess
from pathlib import Path

WIDTH, HEIGHT, FRAMES = 960, 540, 8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory outside the checkout (or Git-ignored)")
    args = parser.parse_args()
    root = args.output.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        parser.error(f"output must be absent or empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    width = WIDTH * 2
    pixels = bytearray([128, 128, 128] * width * HEIGHT)
    randomizer = random.Random(39)
    for _ in range(2500):
        x, y = randomizer.randrange(width), randomizer.randrange(HEIGHT)
        radius = randomizer.choice((2, 3, 4, 5))
        color = tuple(randomizer.randrange(20, 240) for _ in range(3))
        for py in range(max(0, y - radius), min(HEIGHT, y + radius + 1)):
            for px in range(max(0, x - radius), min(width, x + radius + 1)):
                if (px - x) ** 2 + (py - y) ** 2 <= radius**2:
                    offset = (py * width + px) * 3
                    pixels[offset : offset + 3] = bytes(color)
    for frame in range(FRAMES):
        left = frame * 28
        cropped = bytearray()
        for row in range(HEIGHT):
            start = (row * width + left) * 3
            cropped.extend(pixels[start : start + WIDTH * 3])
        (root / f"{frame:03d}.ppm").write_bytes(f"P6\n{WIDTH} {HEIGHT}\n255\n".encode() + cropped)
    destination = root / "synthetic-parallax.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "1", "-i", str(root / "%03d.ppm"), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination)]
    subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
