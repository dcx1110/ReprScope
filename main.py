"""Compatibility entry point. New users can run 'reprscope images'."""

from reprscope.cli import legacy_main as main

if __name__ == "__main__":
    main()
