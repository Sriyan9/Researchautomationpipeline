#!/usr/bin/env python3
"""Source-tree wrapper for the Research Factory CLI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from research_factory.cli import main

if __name__ == "__main__":
    main()
