"""Inspect and cache dual-fisheye projections before reconstruction."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.calibration_source import select_source_calibration
from ffba.dualfisheye.preparation import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--source_fov", type=float, default=200.0)
    parser.add_argument("--radius_scale", type=float, default=25 / 24)
    parser.add_argument("--calibration_json", default="")
    parser.add_argument(
        "--calibration_source",
        choices=("estimated", "insv", "auto"),
        default="auto",
    )
    parser.add_argument("--insv_path", default="")
    parser.add_argument("--insv_mapping_json", default="")
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--num_captures", type=int, default=-1)
    args = parser.parse_args()
    calibrations, selection = select_source_calibration(
        args.dataset,
        mode=args.calibration_source,
        calibration_json=args.calibration_json,
        insv_path=args.insv_path,
        mapping_json=args.insv_mapping_json,
        report_dir=Path(args.output_dir) / "insv_metadata",
        fov=args.source_fov,
        radius_scale=args.radius_scale,
    )
    prepare_dataset(
        args.dataset,
        args.output_dir,
        args.size,
        source_fov=args.source_fov,
        radius_scale=args.radius_scale,
        subsample=args.subsample,
        num_captures=args.num_captures,
        calibrations=calibrations,
    )
    (Path(args.output_dir) / "calibration_source.json").write_text(
        json.dumps(selection, indent=2)
    )


if __name__ == "__main__":
    main()
