"""Generate semantic sky masks for an FFBA dataset using its native DA3 backend."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.sky import (
    DEFAULT_DA3_SOURCE,
    DEFAULT_SKY_MODEL,
    generate_sky_masks,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True, type=Path)
    parser.add_argument("--sfm_dir", required=True, type=Path, help="Converted MoGe/FastGS dataset")
    parser.add_argument("--output_dir", required=True, type=Path, help="Source sky masks, provenance and previews")
    parser.add_argument("--cloud_helper", type=Path, default=None, help="Deprecated and ignored")
    parser.add_argument("--da3_source_dir", default=DEFAULT_DA3_SOURCE, help="Optional DA3 source directory; otherwise use installed SDK")
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_SKY_MODEL)
    parser.add_argument("--eq_width", type=int, default=2048)
    parser.add_argument("--process_res", type=int, default=960)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_captures", type=int, default=0, help="0 runs all; otherwise sample evenly for inspection")
    args = parser.parse_args()
    report = generate_sky_masks(
        args.prepared_dir, args.sfm_dir, args.output_dir,
        helper_path=args.cloud_helper, da3_source_dir=args.da3_source_dir,
        model_dir=args.model_dir, eq_width=args.eq_width, process_res=args.process_res,
        threshold=args.threshold, max_captures=args.max_captures, device=args.device,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "captures"}, indent=2))


if __name__ == "__main__":
    main()
