#!/usr/bin/env python3
"""Run the ordinary-image depth correction/repair stages on existing outputs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", required=True, type=Path, help="Final filtered COLMAP model")
    parser.add_argument("--depth", required=True, type=Path, help="Directory containing depth_npy/ (camera-Z depth)")
    parser.add_argument("--image", required=True, type=Path, help="Working RGB directory used by COLMAP")
    parser.add_argument("--output", required=True, type=Path, help="New depth-postprocess output directory")
    parser.add_argument("--coarse", type=Path, help="Optional pre-BA COLMAP model")
    parser.add_argument("--config", type=Path, help="Formal partial YAML; uses depth_postprocess parameters")
    parser.add_argument("--source_geometry", type=Path,
                        help="JSON keyed by image name with initial low_intrinsic/high_intrinsic; required for differing depth grids")
    cli = parser.parse_args()
    from ffba.config import parse_args
    from ffba.depth.pipeline import run_depth_postprocess, validate_depth_postprocess_runtime

    options = ["--dataset", str(cli.image), "--output_dir", str(cli.output)]
    if cli.config:
        options += ["--config", str(cli.config)]
    args = parse_args(options)
    args.depth_postprocess_enabled = True
    validate_depth_postprocess_runtime(args)
    geometry = json.loads(cli.source_geometry.read_text()) if cli.source_geometry else None
    report = run_depth_postprocess(args, cli.refined, cli.depth, cli.image, cli.output,
                                   coarse_colmap=cli.coarse, source_geometry=geometry)
    print(json.dumps(report["outputs"], indent=2))


if __name__ == "__main__":
    main()
