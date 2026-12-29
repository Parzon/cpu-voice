"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence

from cpu_voice import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments, run the command, return the exit code."""
    parser = argparse.ArgumentParser(
        prog="cpu_voice",
        description="Speech to text and text to speech on the CPU, with exact word times, in one small command",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
