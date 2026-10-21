#!/usr/bin/env python3
"""Independent MoGe-3 depth alignment and trusted-frame TSDF experiment."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.depth.moge_postprocess import main

if __name__ == '__main__':
    main()
