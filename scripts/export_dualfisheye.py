"""Package existing dual-fisheye pinhole views with their final COLMAP poses."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.export import export_downstream_dataset


def main():
    import pycolmap

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--file_mode", choices=("copy", "hardlink"), default="copy")
    args = parser.parse_args()
    report = export_downstream_dataset(
        pycolmap.Reconstruction(args.model_dir), args.prepared_dir, args.output_dir, args.file_mode
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
