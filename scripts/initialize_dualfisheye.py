"""Run and inspect lens-local reconstruction with bridge batches."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.initialization import initialize_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--low_size", type=int, default=280)
    parser.add_argument("--subset_size", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=5)
    parser.add_argument("--sequence_order", choices=("temporal", "appearance"), default="temporal")
    parser.add_argument("--back_view", default="center")
    parser.add_argument("--capture_stride", type=int, default=1)
    parser.add_argument("--num_captures", type=int, default=-1)
    parser.add_argument("--bridge_batches", type=int, default=3)
    parser.add_argument("--bridge_captures", type=int, default=8)
    parser.add_argument("--bridge_pose_conditioning", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    initialize_dataset(**vars(args))


if __name__ == "__main__":
    main()
