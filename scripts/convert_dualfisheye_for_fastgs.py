"""Convert an FFBA downstream export for the existing MoGe / FastGS pipeline."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.fastgs import convert_downstream_for_fastgs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_dir", required=True,
        help="FFBA reconstruction/downstream directory containing manifest.json",
    )
    parser.add_argument("--output_dir", required=True, help="New SfM dataset directory for MoGe / FastGS")
    parser.add_argument("--file_mode", choices=("copy", "hardlink"), default="copy")
    args = parser.parse_args()
    print(json.dumps(convert_downstream_for_fastgs(
        args.input_dir, args.output_dir, args.file_mode
    ), indent=2))


if __name__ == "__main__":
    main()
