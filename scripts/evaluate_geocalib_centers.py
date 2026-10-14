"""Compare center GeoCalib rectification with the estimated projection baseline."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geocalib_evaluation import evaluate_geocalib_centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-json", action="append", required=True,
                        help="Repeat for variants; all branches share one common graph")
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--seed-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-tracks", type=int, default=20000)
    parser.add_argument("--bae-iterations", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-center-shift-control", dest="center_shift_control",
                        action="store_false", help="Disable the restored-principal-point-only control")
    evaluate_geocalib_centers(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
