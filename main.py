"""Run ReprScope from a source checkout."""

import sys

from reprscope.cli import legacy_main
from reprscope.cli import main as run


def main():
    args = sys.argv[1:]
    # Preserve image-only invocations that used flags before subcommands existed.
    if args and args[0].startswith("-") and args[0] not in {"-h", "--help", "--version"}:
        legacy_main()
    else:
        run(args or ["--help"])


if __name__ == "__main__":
    main()
