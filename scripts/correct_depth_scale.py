#!/usr/bin/env python3
"""Compatibility CLI for ffba.depth.correction."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.depth.correction import main
from ffba.depth.correction import (
    apply_model, collect_frame_anchors, fit_frame_model, save_depth_three_formats,
)

if __name__ == "__main__":
    main()
