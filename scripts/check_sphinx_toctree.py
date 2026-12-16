#!/usr/bin/env python3
"""Reject unreadable navigation destinations in a Sphinx warning log."""

import argparse
import sys
from pathlib import Path


def main() -> int:
    """Check the warnings from a completed documentation build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warning_log", type=Path)
    args = parser.parse_args()
    errors = [
        line for line in args.warning_log.read_text(encoding="utf-8").splitlines() if "[toc.not_readable]" in line
    ]
    if errors:
        print("Documentation navigation refers to missing source pages:", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("No unreadable documentation navigation targets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
