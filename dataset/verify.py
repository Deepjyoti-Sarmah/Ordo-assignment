"""Validate a scene manifest using only the Python standard library."""
from __future__ import annotations

import argparse
from pathlib import Path

from scene import load_scene


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=Path(__file__).parent / "example/scene.json")
    args = parser.parse_args()
    try:
        scene = load_scene(args.manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"valid scene v{scene.version}: {scene.title!r}; {len(scene.path_m)} path points, {len(scene.objects)} objects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
