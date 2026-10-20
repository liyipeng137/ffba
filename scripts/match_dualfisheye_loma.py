"""Add masked LoMa matches to the capture-aware SIFT database."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.matching import run_loma_and_merge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--matching_dir", required=True)
    parser.add_argument("--feature_cache", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_loma_and_merge(**vars(args))


if __name__ == "__main__":
    main()
