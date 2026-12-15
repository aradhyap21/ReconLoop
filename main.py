"""Convenience entry point: ``python main.py`` is the same as ``python -m reconloop``."""

import sys

from reconloop.cli import main

if __name__ == "__main__":
    sys.exit(main())
