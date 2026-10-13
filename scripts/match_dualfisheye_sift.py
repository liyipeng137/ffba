"""Build the masked SIFT graph for an inspected dual-fisheye initialization."""

import argparse
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.matching import match_sift_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--initialization_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--capture_stride", type=int, default=1)
    parser.add_argument("--num_captures", type=int, default=-1)
    parser.add_argument("--pose_neighbors", type=int, default=6)
    args = parser.parse_args()
    match_sift_dataset(**vars(args))


if __name__ == "__main__":
    main()
