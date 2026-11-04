#!/usr/bin/env python3
"""Manually generate Pi3X global depth after a completed FFBA reconstruction."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.depth.generation.pipeline import main


if __name__ == '__main__':
    main()
