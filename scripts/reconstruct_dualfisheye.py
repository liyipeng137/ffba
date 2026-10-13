"""Triangulate and optimize an inspected dual-fisheye feature database."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.reconstruction import refine_rig_database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matching_dir", required=True)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--database_path")
    parser.add_argument("--outer_iterations", type=int, default=3)
    parser.add_argument("--bae_iterations", type=int, default=20)
    parser.add_argument("--fixed_extrinsics", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    options = vars(args)
    options["optimize_extrinsics"] = not options.pop("fixed_extrinsics")
    refine_rig_database(**options)


if __name__ == "__main__":
    main()
