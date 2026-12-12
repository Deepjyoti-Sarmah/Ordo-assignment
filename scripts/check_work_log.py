#!/usr/bin/env python3
"""Reject any change to bytes already present in the published work log."""

import subprocess
import sys


LOG = "docs/agents/WORK_LOG.md"


def read_log(revision):
    return subprocess.check_output(["git", "show", f"{revision}:{LOG}"])


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python3 scripts/check_work_log.py BASE [HEAD]")
    baseline = read_log(sys.argv[1])
    candidate = read_log(sys.argv[2] if len(sys.argv) == 3 else "HEAD")
    if not candidate.startswith(baseline):
        sys.exit(f"{LOG}: existing entries must be preserved; append a correction instead")
    print(f"{LOG}: existing bytes preserved")
