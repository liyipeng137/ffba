#!/usr/bin/env python3
"""Compatibility CLI for ffba.depth.diagnostics."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.depth.diagnostics import main
from ffba.depth.colmap import (  # Compatibility for existing external callers.
    camera_center, intrinsics_matrix, load_ff_depth, qvec2rotmat,
    read_colmap_model, umeyama_sim3, read_cameras_bin, read_cameras_txt,
    read_images_bin, read_images_txt, read_points3d_bin, read_points3d_txt,
)

if __name__ == "__main__":
    main()
