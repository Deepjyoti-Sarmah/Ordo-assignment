"""Command line for local reconstruction."""

import argparse
import sys
from pathlib import Path

from ordo.capture import CaptureError
from ordo.change import ChangeInputError, detect_changes
from ordo.reconstruction import reconstruct
from ordo.walk_outputs import WalkOutputError


def main() -> int:
    """Generate local artifacts; nonzero indicates processing failure, not a gate verdict."""
    parser = argparse.ArgumentParser(prog="python -m ordo")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "reconstruct", help="write a local cloud and geometry report"
    )
    command.add_argument("--capture", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    change = commands.add_parser(
        "change", help="register walk 2 to walk 1 and report object changes"
    )
    for name in ("walk1", "objects1", "walk2", "objects2", "output"):
        change.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "change":
        return _change(args)
    capture: object = args.capture
    output: object = args.output
    if not isinstance(capture, Path) or not isinstance(output, Path):
        parser.error("capture and output must be paths")
    try:
        reconstruct(capture, output=output)
    except (CaptureError, OSError) as exc:
        print(f"reconstruct: {exc}", file=sys.stderr)
        return 1
    return 0


def _change(args: argparse.Namespace) -> int:
    paths: dict[str, Path] = {}
    for name in ("walk1", "objects1", "walk2", "objects2", "output"):
        value: object = getattr(args, name)
        if not isinstance(value, Path):
            raise SystemExit(f"change: --{name} must be a path")
        paths[name] = value
    try:
        report = detect_changes(**paths)
    except (WalkOutputError, ChangeInputError, OSError) as exc:
        print(f"change: {exc}", file=sys.stderr)
        return 1
    print(
        f"change: wrote {paths['output'] / 'change_report.json'}; {report['summary']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
