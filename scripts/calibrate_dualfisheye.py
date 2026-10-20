"""Propose optional source intrinsics; candidates require a separate quality A/B."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.calibration import propose_source_calibration

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_points", type=int, default=10000)
    parser.add_argument("--refine_distortion", action="store_true")
    propose_source_calibration(**vars(parser.parse_args()))
